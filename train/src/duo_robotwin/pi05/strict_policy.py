"""Load native π₀.₅ weights strictly and initialize any new Duo projections from the base."""
import os
from pathlib import Path

from safetensors.torch import load_file
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05 import PI05Policy
from comparison import MaskedPI05Policy, VARIANTS, DUO_PREFIXES


def load_policy(path, config=None, variant=None, **kwargs):
    path = Path(path)
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(path / "model.safetensors")
    if config is None:
        config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    variant = variant or os.environ.get("COMPARISON_VARIANT", "duo")
    if variant != "baseline" and variant not in VARIANTS:
        raise ValueError(variant)
    policy = PI05Policy(config) if variant == "baseline" else MaskedPI05Policy(config, variant=variant)
    state = policy._fix_pytorch_state_dict_keys(load_file(path / "model.safetensors"), config)
    state = {key if key.startswith("model.") else "model." + key: value for key, value in state.items()}
    if variant == "baseline":
        policy.load_state_dict(state, strict=True)
        return policy
    own = policy.state_dict()
    duo_keys = {k for k in own if k.startswith("model.") and k[len("model."):].split(".")[0] in DUO_PREFIXES}
    resized = []
    for k in list(state):                       # a duo tensor whose shape changed between variants (stream_embed 2 -> 3 rows)
        if k in duo_keys and k in own and tuple(state[k].shape) != tuple(own[k].shape):
            if k.endswith("stream_embed") and state[k].shape[1:] == own[k].shape[1:]:
                t = own[k].clone(); n = min(state[k].shape[0], own[k].shape[0]); t[:n] = state[k][:n]; state[k] = t; resized.append(k)
            else:
                del state[k]; resized.append(k)
    missing, unexpected = policy.load_state_dict(state, strict=False)
    if unexpected or not set(missing) <= duo_keys:
        raise RuntimeError(f"strict load failed: unexpected={unexpected[:5]} missing={[m for m in missing if m not in duo_keys][:5]}")
    proj = {f"model.{p}.{w}" for p in ("action_in_L", "action_in_R", "action_out_L", "action_out_R") for w in ("weight", "bias")}
    if proj & set(missing):
        policy.model.init_duo_from_base()
        how = f"duo projections initialised from the base ({len(missing)} duo tensors missing)"
    elif missing or resized:
        how = f"duo modules loaded from the checkpoint; fresh: {[m.split('.')[1] for m in missing][:6]}, resized: {[r.split('.')[1] for r in resized]}"
    else:
        how = "duo modules loaded from the checkpoint"
    print(f"STRICT_WEIGHTS_LOADED {path} tensors={len(state)} variant={variant}; {how}", flush=True)
    return policy


def install_strict_loader():
    PI05Policy.from_pretrained = classmethod(
        lambda cls, pretrained_name_or_path, config=None, **kwargs:
        load_policy(pretrained_name_or_path, config))
