"""I42 fine-tuning of Large SharedDuo from official FLOWER pretraining, with exact epoch accounting."""
import argparse
import datetime
import hashlib
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from .flower_dataset import I42Dataset, EpochBatches, file_hash
from .flower_init import build_model
from duo_robotwin.memory import enable_activation_checkpointing
from duo_robotwin.train import checkpoint

ROOT = Path(__file__).resolve().parents[2]


def atomic_json(path, value):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def identity(cfg, dataset):
    files = [*(ROOT / 'real_robot/soft_parcel').glob('*.py'), *(ROOT / 'src/duo_robotwin').glob('*.py'),
             *(ROOT / 'src/flower').rglob('*.py')]
    sources = {str(p.relative_to(ROOT)): file_hash(p) for p in files}
    value = dict(config=cfg, data=dataset.identity, sources=sources)
    value['signature'] = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return value


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def rng_state():
    return dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(), python=random.getstate())


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])


def validate(model, loader, device):
    modes = [m.training for m in model.modules()]
    model.eval()
    numerator = denominator = 0.
    with torch.random.fork_rng(devices=[device.index]), torch.inference_mode():
        torch.manual_seed(12345)
        for batch in loader:
            batch = to_device(batch, device)
            count = int(batch['action_mask'].sum()) * 14
            with torch.autocast('cuda', dtype=torch.bfloat16):
                value = model(batch)
            numerator += float(value) * count
            denominator += count
    for module, mode in zip(model.modules(), modes):
        module.training = mode
    return numerator / max(denominator, 1.)


def append(path, record):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(record, sort_keys=True) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('flower_train.json')))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke-updates', type=int, default=0)
    parser.add_argument('--microbatch', type=int)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    rank, world, local_rank = [int(os.environ.get(k, default))
                               for k, default in [('RANK', 0), ('WORLD_SIZE', 1), ('LOCAL_RANK', 0)]]
    smoke = args.smoke_updates > 0
    if args.microbatch:
        cfg['microbatch'] = args.microbatch
    if smoke:
        cfg['run_id'] += '_gpu_smoke'
        cfg['global_batch'] = cfg['microbatch'] * world
    elif world != 8:
        raise ValueError('The archived full training recipe uses eight ranks')
    device = torch.device('cuda', local_rank)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(cfg['seed'] + rank)
    random.seed(cfg['seed'] + rank)
    np.random.seed(cfg['seed'] + rank)
    run = args.out
    run.mkdir(parents=True, exist_ok=True)
    train = I42Dataset('train', cfg['dataset_root'])
    for name, expected in cfg['dataset_identity'].items():
        if train.identity[name] != expected:
            raise ValueError('I42 source identity changed: ' + name)
    ident = identity(cfg, train)
    signature = ident['signature']
    if rank == 0:
        if not args.resume and (run / 'train.jsonl').exists():
            raise FileExistsError('Existing training log; use resume or a new run id')
        atomic_json(run / 'identity.json', ident)
        atomic_json(run / 'config.json', cfg)
        print('IDENTITY', signature, 'I42', train.num_episodes, len(train), flush=True)
    model = build_model(cfg, official=not args.resume)
    start, best = 0, float('inf')
    if args.resume:
        if smoke:
            raise ValueError('Smoke tests cannot restore the formal run')
        saved = torch.load(run / 'latest.pt', map_location='cpu', weights_only=False, mmap=True)
        if saved['signature'] != signature:
            raise ValueError('Resume signature mismatch')
        model.load_state_dict(saved['model'], strict=True)
        start, best = int(saved['next_update']), saved['best_validation_loss']
    elif rank == 0:
        print('INITIALIZATION', json.dumps(dict(mode=cfg['init_mode'], vlm=cfg['vlm'],
              pretrained_head=cfg['pretrained_head'], sha256=cfg['init_sha256'],
              pretrain_report=model.pretrain_report, optimizer_step=0, data_cursor=0)), flush=True)
    checkpointing = enable_activation_checkpointing(model) if cfg['activation_checkpointing'] else {}
    model.train(True)
    torch.cuda.set_device(local_rank)
    model.to(device)
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=30))
    groups = [dict(params=[p for n, p in model.named_parameters() if p.requires_grad and n.startswith('vlm.')], lr=cfg['lr_vlm']),
              dict(params=[p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('vlm.')], lr=cfg['lr_head'])]
    optimizer = torch.optim.AdamW(groups, betas=tuple(cfg['betas']), weight_decay=cfg['weight_decay'])
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
        restore_rng(saved['rng_by_rank'][rank])
        del saved
    wrapped = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True) if world > 1 else model
    updates_per_epoch = max(1, math.ceil(len(train) / cfg['global_batch']))
    target_updates = int(cfg['updates']) if 'updates' in cfg else None
    epochs = cfg.get('epochs', math.ceil(target_updates / updates_per_epoch))
    plan = EpochBatches(len(train), epochs, cfg['global_batch'], cfg['microbatch'], rank, world,
                        seed=cfg['seed'], start_update=start)
    total_updates = target_updates if target_updates is not None else plan.total_updates
    loader = DataLoader(train, batch_sampler=plan, num_workers=cfg['workers'], pin_memory=True,
                        persistent_workers=cfg['workers'] > 0)
    iterator = iter(loader)
    val_loader = None
    if rank == 0 and not smoke:
        val = I42Dataset('val', cfg['dataset_root'])
        val_loader = DataLoader(Subset(val, val.evaluation_indices(cfg['validation_frames'])),
                                batch_size=cfg['validation_batch'], shuffle=False, num_workers=2, pin_memory=True)
    limit = min(total_updates, start + args.smoke_updates) if smoke else total_updates
    if rank == 0:
        print('READY', dict(world=world, microbatch=cfg['microbatch'], accum=plan.accum,
                            global_batch=cfg['global_batch'], updates=limit, epochs=epochs,
                            activation_checkpointing=checkpointing, primary_checkpoint=cfg['primary_checkpoint']), flush=True)
    last_validation = None
    best_train_loss = float('inf')
    no_improve = 0
    patience = int(cfg.get('early_stop_patience', 0))
    for update in range(start, limit):
        began = time.monotonic()
        batches = [next(iterator) for _ in range(plan.accum)]
        counts = [int(b['action_mask'].sum()) * 14 for b in batches]
        denominator = torch.tensor(sum(counts), dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(denominator)
        denominator = float(denominator)
        if denominator <= 0:
            raise ValueError('No valid training elements')
        multiplier = min(1., (update + 1) / cfg['warmup_updates']) * (
            cfg['final_lr_scale'] + (1 - cfg['final_lr_scale']) * .5 * (1 + math.cos(math.pi * (update + 1) / total_updates)))
        for group, base in zip(optimizer.param_groups, (cfg['lr_vlm'], cfg['lr_head'])):
            group['lr'] = base * multiplier
        optimizer.zero_grad(set_to_none=True)
        local_numerator = 0.
        for micro, (batch, count) in enumerate(zip(batches, counts)):
            batch = to_device(batch, device)
            synchronization = wrapped.no_sync() if world > 1 and micro < plan.accum - 1 else nullcontext()
            with synchronization, torch.autocast('cuda', dtype=torch.bfloat16):
                mean_loss = wrapped(batch)
                loss = mean_loss * (count * world / denominator)
            loss.backward()
            local_numerator += float(mean_loss.detach()) * count
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        numerator = torch.tensor(local_numerator, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(numerator)
        step = update + 1
        train_loss = float(numerator) / denominator
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            no_improve = 0
        else:
            no_improve += 1
        early_stop = not smoke and patience > 0 and no_improve >= patience
        complete = step == total_updates or early_stop
        row = dict(step=step, loss=train_loss, grad_norm=float(grad_norm),
                   update_seconds=time.monotonic() - began, global_batch=cfg['global_batch'],
                   effective_frames=plan.consumed_frames(step), data_epochs=plan.consumed_frames(step) / len(train),
                   lr_head=optimizer.param_groups[1]['lr'], lr_vlm=optimizer.param_groups[0]['lr'],
                   peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                   peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
                   timestamp=time.time(), signature=signature, complete=complete,
                   updates_per_epoch=plan.updates_per_epoch, validation_loss=last_validation)
        if rank == 0:
            append(run / 'train.jsonl', row)
            atomic_json(run / 'status.json', row)
            if smoke or step <= 5 or step % 20 == 0:
                print('TRAIN', json.dumps(row), flush=True)
        do_validation = not smoke and (step % cfg['validation_every'] == 0 or step % plan.updates_per_epoch == 0 or complete)
        do_save = not smoke and (step == cfg['first_save'] or step % cfg['save_every'] == 0 or
                                 step % plan.updates_per_epoch == 0 or complete)
        improved = False
        if do_validation:
            if world > 1:
                dist.barrier()
            if rank == 0:
                last_validation = validate(model, val_loader, device)
                improved = last_validation < best
                best = min(best, last_validation)
                append(run / 'val.jsonl', dict(step=step, loss=last_validation, best=best, frames=cfg['validation_frames']))
                print('VAL', step, last_validation, flush=True)
            if world > 1:
                dist.barrier()
        if do_save or do_validation:
            states = [None] * world
            state = rng_state()
            if world > 1:
                dist.all_gather_object(states, state)
            else:
                states = [state]
            if rank == 0:
                row['validation_loss'] = last_validation
                atomic_json(run / 'status.json', row)
                weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                artifact = dict(schema='flower_sharedduo_i42_v1', model=weights, config=cfg, step=step,
                                data_epochs=row['data_epochs'], signature=signature,
                                norm=dict(state=train.norm_state.to_dict(), action=train.norm_action.to_dict()))
                resume = dict(artifact, optimizer=optimizer.state_dict(), next_update=step,
                              best_validation_loss=best, rng_by_rank=states)
                checkpoint(run / 'latest.pt', resume)
                if improved:
                    checkpoint(run / 'best.pt', artifact)
                if complete:
                    checkpoint(run / 'final.pt', artifact)
                del weights, artifact, resume
            if world > 1:
                dist.barrier()
        if early_stop:
            break
    if rank == 0 and start < limit:
        atomic_json(run / ('SMOKE_PASSED.json' if smoke else 'DONE.json'), row)
        print('SMOKE_PASSED' if smoke else 'DONE', step, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
