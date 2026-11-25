"""Guards and phase boundaries for the pinned native SmolVLA training loop.

Data loading, AdamW, clipping, schedule stepping and native resume semantics
remain in the forked native loop. This module adds no objective or sampler.
"""
import json
import logging
import math
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from lerobot.datasets import compute_sampler_state
from .snapshot import _cpu, _flush, _flush_dir, _sha, capture_exception_snapshot


class TrainingStopped(RuntimeError):
    pass


def certify_checkpoint(root, step, world_size, formal):
    root=Path(root)
    for rank in range(world_size):
        if not (root/f'rank{rank:04d}.pt').is_file():raise RuntimeError('Missing rank state')
    records={str(p.relative_to(root)):{'sha256':_sha(p),'bytes':p.stat().st_size}
             for p in sorted(root.rglob('*')) if p.is_file()
             and p.name not in {'checkpoint_manifest.json','checkpoint_complete'}}
    for name in records:_flush(root/name)
    for sub in sorted(root.rglob('*'),reverse=True):
        if sub.is_dir():_flush_dir(sub)
    manifest=root/'checkpoint_manifest.json'
    manifest.write_text(json.dumps(records,sort_keys=True,indent=2)+'\n');_flush(manifest)
    for name,item in records.items():
        if (root/name).stat().st_size!=item['bytes'] or _sha(root/name)!=item['sha256']:
            raise RuntimeError(f'Persistent checkpoint verification failed: {name}')
    marker={'step':step,'world_size':world_size,'formal':formal,
            'manifest_sha256':_sha(manifest),'optimizer_reset':False}
    (root/'checkpoint_complete').write_text(json.dumps(marker,sort_keys=True)+'\n')
    _flush(root/'checkpoint_complete');_flush_dir(root);_flush_dir(root.parent)
    return marker


def verify_checkpoint(root):
    root=Path(root);marker=json.loads((root/'checkpoint_complete').read_text())
    if _sha(root/'checkpoint_manifest.json')!=marker['manifest_sha256']:
        raise RuntimeError('Checkpoint manifest fingerprint mismatch')
    records=json.loads((root/'checkpoint_manifest.json').read_text())
    for name,item in records.items():
        p=root/name
        if p.stat().st_size!=item['bytes'] or _sha(p)!=item['sha256']:
            raise RuntimeError(f'Checkpoint content mismatch: {name}')
    for rank in range(marker['world_size']):
        if f'rank{rank:04d}.pt' not in records:raise RuntimeError('Missing rank capture')
    return marker


class TrainerRuntime:
    def validate_config(self,cfg):
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if cfg.steps!=100000 or cfg.seed!=1000 or cfg.batch_size*self.world_size!=32:
            raise RuntimeError('Budget, seed or global batch differs from the main baseline')
        if cfg.use_policy_training_preset or cfg.sample_weighting is not None or cfg.policy.use_amp:
            raise RuntimeError('Unexpected optimizer preset override, weighting or AMP')
        if cfg.scheduler.type!='smolvla_duo_baseline100k':raise RuntimeError('Wrong scheduler')
        if cfg.policy.duo_gate_mode!='open':raise RuntimeError('Wrong Duo gate')
        if cfg.resume:
            marker=verify_checkpoint(cfg.checkpoint_path)
            if marker['world_size']!=self.world_size:raise RuntimeError('Resume world size changed')
        elif _sha(cfg.policy.pretrained_path/'model.safetensors')!="7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb":
            raise RuntimeError('Original pretrained initialization fingerprint mismatch')

    def configure(self,cfg,policy,optimizer,scheduler,accelerator,sampler,preprocessor,postprocessor,step):
        self.cfg,self.policy,self.optimizer,self.scheduler=cfg,policy,optimizer,scheduler
        self.acc,self.sampler=accelerator,sampler
        self.pre,self.post=preprocessor,postprocessor
        if accelerator.num_processes!=self.world_size or accelerator.gradient_accumulation_steps!=1:
            raise RuntimeError('World size or accumulation differs from the reviewed run')
        if accelerator.mixed_precision!='no':raise RuntimeError('Native baseline trains with AMP off')
        if accelerator.device.type=='cuda' and accelerator.distributed_type.name!='MULTI_GPU':
            raise RuntimeError('The authorized GPU run requires native DDP')
        self.losses=deque(maxlen=10);self.norms=deque(maxlen=10)
        self.flag=torch.zeros((),device=accelerator.device,dtype=torch.int32)
        self.completed=step;self.last_inputs=None;self.raw=None;self.update_in_progress=False
        self.end_step = next(end for end in (15000, 75000, 100000) if step < end)
        self.guard = dict(instant_loss_max=215.25, rolling10_loss_max=21.525,
                          instant_grad_norm_max=1012.7, rolling10_grad_norm_max=101.27)
        self.last_save = None
        self.source_fingerprints = {p.name: _sha(p) for p in Path(__file__).parent.glob("*.py")}
        self.source_fingerprints["train.py"] = _sha(Path(__file__).parents[1] / "train.py")

    def _any_error(self,error):
        self.flag.fill_(bool(error))
        if self.acc.num_processes>1:dist.all_reduce(self.flag,op=dist.ReduceOp.MAX)
        return bool(self.flag.item())

    def stop(self,reason):
        reasons=[None]*self.acc.num_processes
        if self.acc.num_processes>1:dist.all_gather_object(reasons,reason)
        else:reasons=[reason]
        parent=Path(self.cfg.output_dir)/'exceptions'
        if self.acc.is_main_process:parent.mkdir(parents=True,exist_ok=True)
        self.acc.wait_for_everyone()
        path=parent/f'after{self.completed:06d}'
        cursor={'completed_updates':self.completed,'next_sampler':compute_sampler_state(
            self.completed,len(self.sampler),self.cfg.batch_size,self.acc.num_processes),
            'failing_batch_consumed_but_not_updated':self.update_in_progress,
            'failing_batch_indices':self.raw.get('index') if self.raw else None,
            'failing_batch_episode_indices':self.raw.get('episode_index') if self.raw else None}
        receipt=capture_exception_snapshot(path,policy=self.acc.unwrap_model(self.policy),
            optimizer=self.optimizer,scheduler=self.scheduler,scaler=self.acc.scaler,
            inputs={'raw':self.raw,'processed':self.last_inputs},cursor=cursor,
            config=self.cfg.to_dict(),source_fingerprints=self.source_fingerprints,
            reason=reasons,completed_updates=self.completed)
        if self.acc.is_main_process:
            (Path(self.cfg.output_dir)/'STOPPED.json').write_text(json.dumps({
                'reason':reasons,'snapshot':str(path),'receipt':receipt,
                'automatic_resume':False,'at':time.time()},indent=2))
        raise TrainingStopped(f'Paused after persistent exception snapshot: {path}')

    def input_loaded(self,step,raw,batch,error):
        self.completed=step;self.raw=raw;self.last_inputs=batch
        self.update_in_progress=False
        if self._any_error(error):self.stop(error)

    def before_batch(self,step,raw,batch):
        self.completed=step;self.raw=raw;self.last_inputs=batch;self.update_in_progress=True
        error=None
        for name,value in batch.items():
            if isinstance(value,torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
                error=f'nonfinite input {name}';break
        if self._any_error(error):self.stop(error)
    def forward_failed(self,error):
        if self._any_error(error):self.stop(error)

    def check_loss(self,loss):
        error=None
        if not torch.isfinite(loss):error='nonfinite loss before backward'
        value=loss.detach().float().clone()
        if self.acc.num_processes>1:
            dist.all_reduce(value);value/=self.acc.num_processes
        self.losses.append(value.item())
        if self.losses[-1]>self.guard['instant_loss_max']:error=f'loss hard limit: {self.losses[-1]}'
        if len(self.losses)==10 and sum(self.losses)/10>self.guard['rolling10_loss_max']:
            error=f'rolling10 loss limit: {sum(self.losses)/10}'
        if self._any_error(error):self.stop(error)

    def before_clip(self,policy):
        gradients=[p.grad for p in policy.parameters() if p.grad is not None]
        norm=torch.nn.utils.get_total_norm(gradients,norm_type=2.,error_if_nonfinite=False)
        value=float(norm.detach());error=None
        if not math.isfinite(value):error='nonfinite unmodified gradient norm before clipping'
        self.norms.append(value)
        if value>self.guard['instant_grad_norm_max']:error=f'gradient norm hard limit: {value}'
        if len(self.norms)==10 and sum(self.norms)/10>self.guard['rolling10_grad_norm_max']:
            error=f'rolling10 gradient norm limit: {sum(self.norms)/10}'
        if self._any_error(error):self.stop(error)

    def prepare_save(self,step):
        self.completed=step;self.update_in_progress=False;receipt=None
        target=Path(self.cfg.output_dir)/'checkpoints'/f'{step:06d}'
        error='Refusing to overwrite an existing checkpoint' if target.exists() else None
        if self._any_error(error):self.stop(error)
        if step == 15000:
            model=self.acc.unwrap_model(self.policy)
            native=self.optimizer.optimizer if hasattr(self.optimizer,'optimizer') else self.optimizer
            receipt=model.transition_after15000(native,15000)
            receipt['simulated_boundary']=False
            receipt['actual_completed_updates']=step
            self.cfg.policy.duo_precision_phase=model.config.duo_precision_phase
            # No forward after conversion in this process. A new DDP is required.
        self.transition_receipt=receipt

    def finalize_save(self,path,step):
        path=Path(path)
        self.acc.wait_for_everyone()
        state={'rank':self.acc.process_index,'completed_updates':step,
            'cursor':compute_sampler_state(step,len(self.sampler),self.cfg.batch_size,self.acc.num_processes),
            'last_consumed_indices':_cpu(self.raw.get('index')),
            'last_consumed_episodes':_cpu(self.raw.get('episode_index')),
            'rng':{'python':random.getstate(),'numpy':np.random.get_state(),
                   'torch_cpu':torch.get_rng_state(),
                   'torch_cuda':{'device':torch.cuda.current_device(),'state':torch.cuda.get_rng_state()}
                                if torch.cuda.is_initialized() else None},
            'scaler':self.acc.scaler.state_dict() if self.acc.scaler else None,
            'resume_rng_policy':'native baseline loads main-rank RNG before constructing DataLoader',
            'precision_transition':self.transition_receipt}
        if torch.cuda.is_initialized():state['peak_cuda_memory_bytes']=torch.cuda.max_memory_allocated()
        error=None
        try:
            target=path/f'rank{self.acc.process_index:04d}.pt';torch.save(state,target);_flush(target)
        except Exception as exception:error=f'rank-state save failed: {exception!r}'
        if self._any_error(error):self.stop(error)
        error=None
        if self.acc.is_main_process:
            try:
                (path/'source_fingerprints.json').write_text(json.dumps(self.source_fingerprints,indent=2))
                self.last_save=certify_checkpoint(path,step,self.acc.num_processes,True)
            except Exception as exception:error=f'persistent checkpoint certification failed: {exception!r}'
        if self._any_error(error):self.stop(error)
        if step==self.end_step and self.acc.is_main_process:
            (Path(self.cfg.output_dir)/'phase_complete.json').write_text(json.dumps({
                'step':step,'checkpoint':str(path),'phase':self.cfg.policy.duo_precision_phase,
                'formal':True,'at':time.time(),'receipt':self.last_save},indent=2))

    def finish(self,step):
        if step!=self.end_step:raise RuntimeError('Unexpected phase termination')
        # torchrun collapses nonzero worker exits into a launcher failure. A
        # successful intermediate handoff therefore exits0 and is identified
        # by the certified exact-step marker, never by a special nonzero code.


RUNTIME=TrainerRuntime()
