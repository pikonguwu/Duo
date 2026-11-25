"""Paired deterministic global batches, full-batch masked loss, DDP and resumable optimizer state."""
import argparse
import contextlib
import fcntl
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from .data import RoboDojoDataset
from .model import FlowerPolicy
from .protocol import atomic_json, batch_plan, code_identity, digest, load_config, initial_sources


def step_randomness(seed, step, size, batch, chunk, dropout):
    # Dedicated CPU generator: architecture/dropout/microbatch do not alter data, t or noise.
    g=torch.Generator().manual_seed(seed+1_000_003*step)
    indices=torch.randint(size,(batch,),generator=g)
    t=(torch.rand(1,generator=g)+torch.arange(batch)/batch) % (1-1e-5)
    noise=torch.randn(batch,chunk,14,generator=g)
    keep=(torch.rand(batch,generator=g)>=dropout).float()
    return indices,noise,t,keep


class PlannedBatches:
    def __init__(self,cfg,size,rank,plan,start=0,stop=None):
        self.cfg,self.size,self.rank,self.plan,self.start=cfg,size,rank,plan,start
        self.stop=cfg['train']['updates'] if stop is None else stop
    def __iter__(self):
        p=self.plan
        for step in range(self.start,self.stop):
            g=torch.Generator().manual_seed(self.cfg['train']['seed']+1_000_003*step)
            ids=torch.randint(self.size,(p['global_batch'],),generator=g).tolist()
            for acc in range(p['accumulation']):
                start=(acc*p['world_size']+self.rank)*p['microbatch']
                yield ids[start:start+p['microbatch']]
    def __len__(self):return (self.stop-self.start)*self.plan['accumulation']


def optimizer_for(model,cfg):
    groups={}
    for name,p in model.named_parameters():
        if not p.requires_grad:continue
        is_vlm=name.startswith('vlm.')
        decay=not (p.ndim<2 or 'norm' in name.lower())
        groups.setdefault((is_vlm,decay),[]).append(p)
    return torch.optim.AdamW([{'params':params,'lr':cfg['train']['lr_vlm' if vlm else 'lr_head'],
        'initial_lr':cfg['train']['lr_vlm' if vlm else 'lr_head'], 'weight_decay':cfg['train']['weight_decay'] if decay else 0.} for (vlm,decay),params in groups.items()],betas=tuple(cfg['train']['betas']))


def schedule_factor(step,cfg):
    warm,total=cfg['train']['warmup_updates'],cfg['train']['updates']
    if step<warm:return (step+1)/warm
    f=(step-warm)/max(1,total-warm)
    return .5*(1+math.cos(math.pi*f))


def initialize(cfg):
    torch.manual_seed(cfg['train']['seed']);np.random.seed(cfg['train']['seed']);random.seed(cfg['train']['seed'])
    model=FlowerPolicy(cfg['model'])
    report=model.head.load_oxe(torch.load(cfg['initialization']['oxe_head'],map_location='cpu',weights_only=True,mmap=True))
    return model,report



def checkpoint_due(step, stop, train_cfg):
    return step % train_cfg['save_every'] == 0 or step % train_cfg['keep_every'] == 0 or step == stop


def save_checkpoint(dest, run, artifact, optimizer_state, keep_every):
    """Write retained full snapshots before replacing the latest resume point."""
    dest, run = Path(dest), Path(run)
    pending = dest / 'latest.pt.tmp'
    # A crash may leave pending linked to a retained snapshot; never truncate it.
    pending.unlink(missing_ok=True)
    torch.save(dict(**artifact, optimizer=optimizer_state), pending)
    retained = None
    if artifact['step'] % keep_every == 0:
        retained = dest / f"step_{artifact['step']:06d}.pt"
        os.replace(pending, retained)
        # Replacing latest on future saves leaves this historical inode intact.
        os.link(retained, pending)
    os.replace(pending, dest / 'latest.pt')
    if artifact['complete']:
        torch.save(artifact, dest / 'final.pt.tmp')
        os.replace(dest / 'final.pt.tmp', dest / 'final.pt')
    checkpoint = str(dest / ('final.pt' if artifact['complete'] else 'latest.pt'))
    atomic_json(run / 'status.json', dict(step=artifact['step'], complete=artifact['complete'],
        checkpoint=checkpoint, retained_checkpoint=str(retained) if retained else None))


def run(cfg,plan,out,resume=False,stop_after=None,device_type="cuda"):
    world,rank=int(os.environ.get('WORLD_SIZE','1')),int(os.environ.get('RANK','0'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if world!=plan['world_size']:raise ValueError('Batch plan world size differs from launch')
    device = torch.device("cuda", local) if device_type == "cuda" else torch.device("cpu")
    if device_type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable.')
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world>1:dist.init_process_group('nccl' if device_type == 'cuda' else 'gloo')
    run = Path(out).resolve()
    dest = run / 'checkpoints'
    lock = None
    if rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        lock = (run / '.train.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dataset=RoboDojoDataset(cfg['data']['manifest'],chunk=cfg['model']['chunk'])
    dataset.verify(full_sources=rank==0)
    if not dataset.meta['video_hashes_complete']:raise ValueError('Formal training requires fully hashed training videos')
    if dataset.meta['fps']!=cfg['model']['control_hz']:raise ValueError('Control frequency does not match training data')
    sources=[initial_sources(cfg) if rank==0 else None]
    if world>1:dist.broadcast_object_list(sources,src=0)
    identity={'initial_sources':sources[0],'config':cfg,'batch_plan':plan,'data':dataset.meta['identity'],
              'code':code_identity(),'device_type':device_type}
    signature=digest(identity)
    if rank==0:
        if not resume and any(p.name != '.train.lock' for p in run.iterdir()):
            raise FileExistsError(f'Use a new run directory: {run}')
        dest.mkdir(parents=True,exist_ok=True)
        if resume and json.loads((run/'manifest.json').read_text())['signature']!=signature:
            raise ValueError('Resume source/config/data/hardware plan mismatch')
        atomic_json(run/'manifest.json',dict(signature=signature,**identity))
    if world>1:dist.barrier()
    model,init_report=initialize(cfg)
    model.to(device).train();optimizer=optimizer_for(model,cfg)
    start=0
    if resume:
        ck=torch.load(dest/'latest.pt',map_location='cpu',weights_only=False)
        if ck['signature']!=signature:raise ValueError('Checkpoint identity mismatch')
        model.load_state_dict(ck['model'],strict=True);optimizer.load_state_dict(ck['optimizer']);start=ck['step']
        del ck
    if rank==0:atomic_json(run/'initialization.json',init_report)
    raw=model
    if world>1:model=DDP(model,device_ids=[local] if device_type == "cuda" else None,find_unused_parameters=False)
    stop=min(stop_after or cfg['train']['updates'],cfg['train']['updates'])
    if not start < stop:raise ValueError('Checkpoint already reached the requested budget.')
    sampler=PlannedBatches(cfg,len(dataset),rank,plan,start,stop)
    loader=DataLoader(dataset,batch_sampler=sampler,num_workers=cfg['train']['workers'],pin_memory=device_type == "cuda",
                      persistent_workers=cfg['train']['workers']>0)
    iterator=iter(loader);base_lrs=[g['initial_lr'] for g in optimizer.param_groups]
    started=time.monotonic()
    for step in range(start,stop):
        ids,noise,t,keep=step_randomness(cfg['train']['seed'],step,len(dataset),plan['global_batch'],cfg['model']['chunk'],cfg['model']['state_dropout'])
        denom=float(dataset.valid_steps(ids.numpy()).sum()*14)
        optimizer.zero_grad(set_to_none=True);numerator=torch.zeros((),device=device)
        for acc in range(plan['accumulation']):
            batch=next(iterator)
            offset=(acc*world+rank)*plan['microbatch'];sl=slice(offset,offset+plan['microbatch'])
            if batch['index'].tolist()!=ids[sl].tolist():raise RuntimeError('Data sampler diverged from fair global schedule')
            batch={k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            torch.manual_seed(cfg['train']['seed']+step*100003+acc*world+rank)
            sync=model.no_sync() if world>1 and acc+1<plan['accumulation'] else contextlib.nullcontext()
            with sync:
                with torch.autocast(device_type,dtype=torch.bfloat16,enabled=device_type == "cuda"):
                    loss=model(batch,noise[sl].to(device),t[sl].to(device),keep[sl].to(device))
                    scaled=loss*(world/denom)
                finite=torch.isfinite(loss.detach()).to(torch.int32)
                if world>1:dist.all_reduce(finite,op=dist.ReduceOp.MIN)
                if not int(finite):raise FloatingPointError('Nonfinite training loss')
                scaled.backward()
            numerator+=loss.detach()
        grad=torch.nn.utils.clip_grad_norm_(raw.parameters(),cfg['train']['grad_clip'],error_if_nonfinite=True)
        for group,lr in zip(optimizer.param_groups,base_lrs):group['lr']=lr*schedule_factor(step,cfg)
        optimizer.step()
        if world>1:dist.all_reduce(numerator)
        complete=step+1==cfg['train']['updates']
        if rank==0:
            with (run/'train.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step+1,loss=float(numerator/denom),grad_norm=float(grad),elapsed_s=time.monotonic()-started,
                    global_batch=plan['global_batch'],microbatch=plan['microbatch'],accumulation=plan['accumulation']))+'\n')
        if checkpoint_due(step+1, stop, cfg['train']):
            if rank==0:
                artifact=dict(format_version=1,initial_sources=sources[0],batch_plan=plan,config=cfg,norm=dataset.meta['norm'],data_identity=dataset.meta['identity'],
                    signature=signature,step=step+1,complete=complete,model=raw.state_dict())
                save_checkpoint(dest, run, artifact, optimizer.state_dict(), cfg['train']['keep_every'])
            if world>1:dist.barrier()
    if world>1:dist.destroy_process_group()
    if lock is not None:lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--florence', type=Path, required=True)
    parser.add_argument('--pretrained-head', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--microbatch', type=int, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stop_after is not None and not 1 <= args.stop_after <= cfg['train']['updates']:
        parser.error('--stop-after must lie within the training budget')
    if not args.manifest.is_file() or not args.florence.is_dir() or not args.pretrained_head.is_file():
        parser.error('Supply local manifest, Florence directory, and trusted FLOWER initialization weights.')
    cfg['model']['vlm_path'] = str(args.florence.resolve())
    cfg['initialization'] = {'oxe_head': str(args.pretrained_head.resolve())}
    cfg['data'] = {'manifest': str(args.manifest.resolve())}
    plan = batch_plan(cfg['train']['global_batch'], int(os.environ.get('WORLD_SIZE', '1')), args.microbatch)
    run(cfg, plan, args.out, args.resume, args.stop_after, args.device)


if __name__=='__main__':main()
