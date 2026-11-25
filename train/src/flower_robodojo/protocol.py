"""Experiment identity, storage and paired-training contracts (stdlib only)."""
import copy
import hashlib
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
VARIANTS = ('baseline', 'duo')
DUO_ARCHITECTURE = 'flower_sharedduo'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def validate_model_contract(m):
    if m['variant'] not in VARIANTS or m['vlm_variant'] != 'large':
        raise ValueError('This experiment supports FLOWER-Large baseline/duo only')
    if m['architecture'] != ('flower' if m['variant'] == 'baseline' else DUO_ARCHITECTURE):
        raise ValueError('Wrong architecture; Duo must use FLOWER Shared-Duo')
    if m['gate_mode'] != ('none' if m['variant'] == 'baseline' else 'open'):
        raise ValueError('Formal Duo requires gate=open in both training and evaluation')
    if m['variant'] == 'duo' and m['state_dropout'] != 0:
        raise ValueError('Shared-Duo requires state_dropout=0')


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    m, tr = cfg['model'], cfg['train']
    validate_model_contract(m)
    if m['action_dim'] != 14 or m['chunk'] != 50 or m['sampling_steps'] < 1:
        raise ValueError('Invalid ARX X5 action/chunk contract')
    if tr['global_batch'] < 1 or tr['updates'] < 1 or tr['checkpoint_selection'] != 'final':
        raise ValueError('Invalid shared training budget/checkpoint-selection policy')
    if any(type(tr.get(k)) is not int or tr[k] < 1 for k in ('save_every', 'keep_every')):
        raise ValueError('Checkpoint intervals must be positive integers')
    return cfg


def shared_config(cfg):
    out = copy.deepcopy(cfg)
    for key in ('variant', 'architecture', 'gate_mode'):
        del out['model'][key]
    return out


def assert_fair_pair(base, duo):
    validate_model_contract(base['model'])
    validate_model_contract(duo['model'])
    if base['model']['variant'] != 'baseline' or duo['model']['variant'] != 'duo':
        raise ValueError('Expected baseline then duo')
    if shared_config(base) != shared_config(duo):
        raise ValueError('Unfair pair: configurations differ beyond the declared architecture change')
    return digest(shared_config(base))


def calibration_identity(base, duo):
    """Architecture and source changes invalidate previous memory measurements."""
    return digest({'baseline': base, 'duo': duo, 'code': code_identity()})


def batch_plan(global_batch, world_size, microbatch):
    if min(global_batch, world_size, microbatch) < 1 or global_batch % (world_size * microbatch):
        raise ValueError('global_batch must divide exactly by world_size × microbatch')
    return dict(global_batch=global_batch, world_size=world_size, microbatch=microbatch,
                accumulation=global_batch // (world_size * microbatch))


def code_identity():
    return digest({str(p.relative_to(PROJECT)): sha256(p)
                   for folder in ('flower_robodojo',)
                   for p in sorted((PROJECT / folder).rglob('*'))
                   if p.is_file() and 'evaluation' not in p.relative_to(PROJECT).parts
                   and p.suffix in ('.py', '.sh', '.yml', '.json')})


def initial_sources(cfg):
    """Hash the supplied Florence model, code, and tokenization assets."""
    import torch
    import importlib.metadata
    root=Path(cfg['model']['vlm_path'])
    files={str(p.relative_to(root)):sha256(p) for p in sorted(root.rglob('*'))
           if p.is_file() and p.suffix in ('.json','.txt','.py','.safetensors','.bin','.model')
           and '.cache' not in p.parts}
    if not any(n.endswith(('.safetensors','.bin')) for n in files):raise FileNotFoundError('Missing local Florence weight files')
    return dict(vlm_files=files,oxe_sha256=sha256(cfg['initialization']['oxe_head']),code=code_identity(),
                torch=str(torch.__version__),cuda=torch.version.cuda,
                packages={n:importlib.metadata.version(n) for n in ('transformers','timm','numpy','av','pyarrow')})
