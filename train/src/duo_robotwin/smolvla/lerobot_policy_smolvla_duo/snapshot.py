"""Persistent collective exception capture; this module never resumes training.

Call from every surviving rank at the same safe point. A dead rank/process-group
failure cannot be certified by this protocol and must leave no completion marker.
"""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(16*1024*1024):h.update(block)
    return h.hexdigest()


def _flush(path):
    with Path(path).open('rb') as f:os.fsync(f.fileno())


def _flush_dir(path):
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def _cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:_cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [_cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(_cpu(v) for v in value)
    return value


def _collect(value,world):
    if world==1:return [value]
    values=[None]*world;dist.all_gather_object(values,value);return values


def capture_exception_snapshot(path,*,policy,optimizer,scheduler,scaler,
                               inputs,cursor,config,source_fingerprints,reason,
                               completed_updates):
    """All ranks write CPU copies, fsync and rehash before rank0 certifies.

    `cursor` must be the caller's real consumed-batch/sampler cursor, not merely
    a DataLoader's prefetched position. Certifying cursor semantics belongs to
    trainer integration. Optimizer, gradients and RNG are never cleared here.
    """
    distributed=dist.is_available() and dist.is_initialized()
    rank=dist.get_rank() if distributed else 0
    world=dist.get_world_size() if distributed else 1
    root=Path(path)
    error=None
    if rank==0:
        try:root.mkdir(parents=False,exist_ok=False);_flush_dir(root.parent)
        except BaseException as e:error=repr(e)
    failures=_collect(error,world)
    if any(failures):raise RuntimeError(f'Snapshot directory failed: {failures}')
    error=None
    try:
        model=policy.module if hasattr(policy,'module') else policy
        gradients={name:None if param.grad is None else _cpu(param.grad)
                   for name,param in model.named_parameters()}
        state={'rank':rank,'world_size':world,'reason':reason,
               'completed_updates':completed_updates,'cursor':_cpu(cursor),
               'inputs':_cpu(inputs),'gradients':gradients,
               'rng':{'python':random.getstate(),'numpy':np.random.get_state(),
                      'torch_cpu':torch.get_rng_state(),
                      'torch_cuda':{'device':torch.cuda.current_device(),
                                    'state':torch.cuda.get_rng_state()} if torch.cuda.is_initialized() else None}}
        target=root/f'rank{rank:04d}.pt';torch.save(state,target);_flush(target)
        if rank==0:
            # The actual implementation's own strict model/config save path.
            model.save_pretrained(root/'model')
            torch.save({'optimizer':_cpu(optimizer.state_dict()),
                        'scheduler':scheduler.state_dict() if scheduler else None,
                        'scaler':scaler.state_dict() if scaler else None},root/'training_state.pt')
            (root/'context.json').write_text(json.dumps({'config':config,
                'source_fingerprints':source_fingerprints,'reason':reason,
                'completed_updates':completed_updates,'world_size':world,
                'automatic_resume':False},indent=2,sort_keys=True)+'\n')
            for f in root.rglob('*'):
                if f.is_file():_flush(f)
            _flush_dir(root/'model')
        _flush_dir(root)
    except BaseException as e:error=repr(e)
    failures=_collect(error,world)
    if any(failures):raise RuntimeError(f'Incomplete exception snapshot, no completion marker: {failures}')
    error=None;receipt=None
    if rank==0:
        try:
            records={str(f.relative_to(root)):{'bytes':f.stat().st_size,'sha256':_sha(f)}
                     for f in sorted(root.rglob('*')) if f.is_file()}
            expected={f'rank{i:04d}.pt' for i in range(world)}
            if not expected.issubset(records):raise RuntimeError('Missing rank snapshot')
            manifest=root/'manifest.json';manifest.write_text(json.dumps(records,indent=2,sort_keys=True)+'\n');_flush(manifest)
            # Read the persistent files again before certifying completion.
            for name,item in records.items():
                f=root/name
                if f.stat().st_size!=item['bytes'] or _sha(f)!=item['sha256']:
                    raise RuntimeError(f'Persistent verification failed: {name}')
            receipt={'manifest_sha256':_sha(manifest),'world_size':world,
                     'completed_updates':completed_updates,'automatic_resume':False}
            marker=root/'snapshot_complete';marker.write_text(json.dumps(receipt,sort_keys=True)+'\n')
            _flush(marker);_flush_dir(root);_flush_dir(root.parent)
        except BaseException as e:
            (root/'snapshot_complete').unlink(missing_ok=True);error=repr(e)
    failures=_collect(error,world)
    if any(failures):raise RuntimeError(f'Snapshot certification failed: {failures}')
    if distributed:
        result=[receipt];dist.broadcast_object_list(result,src=0);receipt=result[0]
    return receipt


def verify_exception_snapshot(path):
    root=Path(path);receipt=json.loads((root/'snapshot_complete').read_text())
    if _sha(root/'manifest.json')!=receipt['manifest_sha256']:
        raise RuntimeError('Manifest SHA mismatch')
    records=json.loads((root/'manifest.json').read_text())
    for name,item in records.items():
        f=root/name
        if f.stat().st_size!=item['bytes'] or _sha(f)!=item['sha256']:
            raise RuntimeError(f'Snapshot artifact mismatch: {name}')
    for rank in range(receipt['world_size']):
        if f'rank{rank:04d}.pt' not in records:raise RuntimeError('Missing rank state')
    return receipt
