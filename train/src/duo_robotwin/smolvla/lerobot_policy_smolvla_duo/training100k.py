"""The verified baseline's LR and parameter precision, independent of Duo masks.

The precision transition is an unwrapped-model/checkpoint boundary operation.
DDP must be reconstructed afterwards: live DDP buckets cannot be reused across
parameter dtype changes. No optimizer step, new RNG draw or state reset occurs.
"""
import math
from dataclasses import dataclass

import torch
from torch.optim.lr_scheduler import LambdaLR
from lerobot.optim.schedulers import LRSchedulerConfig

PHASES = ("initial", "after15000")


def precision_modules(policy):
    vlm = policy.model.vlm_with_expert.vlm
    return (vlm.model.vision_model, vlm.model.connector, vlm.lm_head)


def apply_precision_phase(policy, phase):
    if phase not in PHASES:
        raise ValueError(phase)
    # Initialization already reconstructs the full VLM in BF16. Restrict the
    # change to the exact three groups observed in 15k/75k/100k headers.
    if phase == "after15000":
        for module in precision_modules(policy):
            module.to(dtype=torch.float32)


def transition_after15000(policy, optimizer, completed_updates):
    if completed_updates != 15000 or policy.config.duo_precision_phase != "initial":
        raise ValueError("Precision transition is allowed once, after update 15000")
    if hasattr(policy, "module") or not isinstance(optimizer, torch.optim.Optimizer):
        raise ValueError("Use an unwrapped policy and native optimizer before rebuilding DDP")
    if any(p.grad is not None for p in policy.parameters()):
        raise ValueError("Finish zero_grad(set_to_none=True) before precision conversion")
    identities = {n: id(p) for n, p in policy.named_parameters()}
    flags = {n: p.requires_grad for n, p in policy.named_parameters()}
    groups = [tuple(id(p) for p in g['params']) for g in optimizer.param_groups]
    changed = {id(p): p for m in precision_modules(policy) for p in m.parameters()}
    apply_precision_phase(policy, "after15000")
    if identities != {n: id(p) for n, p in policy.named_parameters()}:
        raise RuntimeError("Module conversion replaced Parameter objects; optimizer is invalid")
    for p in changed.values():
        # This reproduces torch Optimizer.load_state_dict's tensor casting into
        # FP32 parameters at the baseline's restored-15k boundary. Scalar step
        # counters retain their original dtype/device and values.
        for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            if name in optimizer.state.get(p, {}):
                optimizer.state[p][name] = optimizer.state[p][name].to(dtype=p.dtype)
    assert groups == [tuple(id(p) for p in g['params']) for g in optimizer.param_groups]
    assert flags == {n: p.requires_grad for n, p in policy.named_parameters()}
    policy.config.duo_precision_phase = "after15000"
    return {'completed_updates': 15000, 'changed_parameters': len(changed),
            'phase': 'after15000', 'optimizer_reset': False, 'DDP_rebuild_required': True}


@LRSchedulerConfig.register_subclass("smolvla_duo_baseline100k")
@dataclass
class Baseline100kSchedulerConfig(LRSchedulerConfig):
    num_warmup_steps: int = 1000
    original_decay_steps: int = 20000
    peak_lr: float = 1e-4
    anchor_step: int = 15000
    anchor_lr: float = 1.677854441715581e-5
    end_step: int = 100000
    decay_lr: float = 2.5e-6

    def lr_at(self, step):
        if step <= self.anchor_step:
            if step < self.num_warmup_steps:
                if step <= 0:
                    return self.peak_lr / (self.num_warmup_steps + 1)
                frac = 1 - step / self.num_warmup_steps
                return self.peak_lr * ((1 / (self.num_warmup_steps + 1) - 1) * frac + 1)
            decay = .5 * (1 + math.cos(math.pi * min(step, self.original_decay_steps) / self.original_decay_steps))
            return self.peak_lr * ((1 - self.decay_lr / self.peak_lr) * decay + self.decay_lr / self.peak_lr)
        progress = max(0., min(1., (step-self.anchor_step)/(self.end_step-self.anchor_step)))
        return self.decay_lr + .5*(self.anchor_lr-self.decay_lr)*(1+math.cos(math.pi*progress))

    def build(self, optimizer, num_training_steps):
        if num_training_steps not in (self.anchor_step, self.end_step) or len(optimizer.param_groups) != 1:
            raise ValueError("The verified baseline requires the 15k or 100k boundary and one optimizer group")
        # The transition's LR is continuous with the saved original 15k state.
        if abs(self.lr_at(self.anchor_step)-self.anchor_lr) > 1e-16:
            raise ValueError("Original15k LR disagrees with the persisted baseline anchor")
        return LambdaLR(optimizer, lambda step: self.lr_at(step)/self.peak_lr, last_epoch=-1)
