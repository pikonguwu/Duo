from pathlib import Path
from safetensors.torch import load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import PI05Policy

def load_policy(path, config=None, **kwargs):
    path = Path(path)
    if config is None:
        config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    policy = PI05Policy(config)
    state = policy._fix_pytorch_state_dict_keys(load_file(path/'model.safetensors'), config)
    state = {k if k.startswith('model.') else 'model.'+k: v for k,v in state.items()}
    policy.load_state_dict(state, strict=True)
    print(f'STRICT_WEIGHTS_LOADED {path} tensors={len(state)} standard_pi05', flush=True)
    return policy

def install_strict_loader():
    PI05Policy.from_pretrained = classmethod(lambda cls, pretrained_name_or_path, config=None, **kwargs: load_policy(pretrained_name_or_path, config))
