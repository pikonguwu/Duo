"""Optional activation recomputation; state_dict keys and model math are unchanged."""
import functools
import types
import torch
from torch.utils.checkpoint import checkpoint

def _wrap(module):
    if getattr(module, "_flower_activation_checkpointed", False):
        return
    original = module.forward
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if torch.is_grad_enabled():
            return checkpoint(original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        return original(*args, **kwargs)
    module.forward = types.MethodType(forward, module)
    module._flower_activation_checkpointed = True

def enable_activation_checkpointing(model):
    keys = tuple(model.state_dict())
    groups = {
        "vision_stages": list(model.vlm.vision_tower.blocks),
        "florence_encoder_layers": list(model.vlm.get_encoder().layers),
        "flow_blocks": list(model.dit),
    }
    for modules in groups.values():
        for module in modules:
            _wrap(module)
    assert tuple(model.state_dict()) == keys
    return {key:len(value) for key,value in groups.items()}
