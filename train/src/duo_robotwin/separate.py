"""FLOWER + Duo, SEPARATE-head variant: the matched "two action heads" ablation of FlowerSharedDuo.

Identical to FlowerSharedDuo (same Florence-2 pass over [head, left wrist, right wrist, prompt, text], same per-arm
state/action tokens, encoders, readouts, stream embedding, RoPE positions, time-causal mask, flow-matching loss, sampler)
except that each arm has its OWN action expert:

  * left tokens  [s_L, a_L(0..H-1)] -> self.dit   + self.adaln["bimanual_nav"]   (pretrained FLOWER weights)
  * right tokens [s_R, a_R(0..H-1)] -> self.dit_R + self.adaln_R                 (a second copy of the same weights)

There is no attention between the arms (each expert only sees its own 1 + H tokens). Both experts cross-attend to the
same observation context, so the only difference from FlowerSharedDuo(gate="closed") is untied expert weights.
"""
import copy
import types

import torch

from .shared import ARM, FlowerSharedDuo, _rope_self_attn_forward
from flower.models.networks.transformers import stateless_norm


class FlowerSeparateDuo(FlowerSharedDuo):
    def __init__(self, vlm_path, pretrained_head=None, **kwargs):
        kwargs["gate"] = "closed"
        super().__init__(vlm_path, pretrained_head=pretrained_head, **kwargs)
        # copied after the pretrained head is loaded, so both experts start from the same FLOWER weights
        self.dit_R = copy.deepcopy(self.dit)
        self.adaln_R = copy.deepcopy(self.adaln["bimanual_nav"])
        for blk in self.dit_R:
            blk.self_attn.forward = types.MethodType(_rope_self_attn_forward, blk.self_attn)
            blk.self_attn._duo_pos = None

    def velocity(self, x, t, cond):
        dtype = next(self.dit.parameters()).dtype
        B, H, _ = x.shape
        x = x.to(dtype)
        state = cond["state"].to(dtype)
        context = cond["context"].to(dtype)
        one = torch.ones(B, 1, device=x.device, dtype=dtype)
        timing = stateless_norm(self.t_embedder(t.to(dtype))) + stateless_norm(cond["frequency"].to(dtype))
        e0, e1 = self.stream_embed[0].to(dtype), self.stream_embed[1].to(dtype)
        sL = self.state_in_L(torch.cat([state[:, :ARM], one], -1))[:, None]
        sR = self.state_in_R(torch.cat([state[:, ARM:], one], -1))[:, None]
        hL = torch.cat([sL + e0, self.action_in_L(x[..., :ARM]) + e0], 1)
        hR = torch.cat([sR + e1, self.action_in_R(x[..., ARM:]) + e1], 1)
        pos = torch.arange(H + 1, device=x.device)
        later = pos[None, :] > pos[:, None]                    # key time > query time -> blocked
        mask = later.unsqueeze(0).expand(B, -1, -1)
        for stack, adaln, h, side in ((self.dit, self.adaln["bimanual_nav"], hL, "L"),
                                      (self.dit_R, self.adaln_R, hR, "R")):
            global_adaln = adaln(timing)
            for blk in stack:
                blk.self_attn._duo_pos = pos
            for blk in stack:
                h = blk(h, timing, context=context, custom_attn_mask=mask, global_adaln=global_adaln)
            if side == "L":
                hL = h
            else:
                hR = h
        return torch.cat((self.action_out_L(hL[:, 1:]), self.action_out_R(hR[:, 1:])), dim=-1)


def build_model(arch, vlm_path, **kwargs):
    if arch == "separate":
        return FlowerSeparateDuo(vlm_path, **kwargs)
    return FlowerSharedDuo(vlm_path, **kwargs)
