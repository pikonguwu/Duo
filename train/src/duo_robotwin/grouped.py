"""FLOWER Large Duo action-token ablations; retain TWO original state tokens.

The backbone, VLM prefix, AdaLN, flow loss and Euler sampler come unchanged
from the original shared Duo. Only action tokenization and its input/output
projections change. Raw 14-D order is restored before loss and sampling.
"""
import copy

import torch
from torch import nn

from .shared import FlowerSharedDuo as OriginalSharedDuo
from flower.models.networks.transformers import stateless_norm
from .action_groups import (ARMS_GRIPPERS_GROUPS, STATE_TOKEN_MODE, INTERLEAVED4_GROUPS, group_stream_ids,
                            layout, restore_order, validate_groups)


class FlowerSharedDuo(OriginalSharedDuo):
    def __init__(self, vlm_path, chunk=50, freeze_vlm=False, dit_dim=1024,
                 n_layers=12, n_heads=16, sample_steps=4, pretrained_head=None,
                 gate="open", token_groups=None, state_token_mode=STATE_TOKEN_MODE):
        groups = validate_groups(ARMS_GRIPPERS_GROUPS if token_groups is None else token_groups)
        if state_token_mode != STATE_TOKEN_MODE:
            raise ValueError("Only action tokens may split; retain the two 7-D arm states")
        # Construct the ORIGINAL 7+7 model first. In particular its state encoders,
        # two arm stream embeddings, shared DiT and RNG consumption are unchanged.
        super().__init__(vlm_path, chunk=chunk, freeze_vlm=freeze_vlm, dit_dim=dit_dim,
                         n_layers=n_layers, n_heads=n_heads, sample_steps=sample_steps,
                         pretrained_head=pretrained_head, gate=gate)
        self.token_groups = groups
        self.state_token_mode = state_token_mode
        self.group_stream_ids = group_stream_ids(groups)
        self.is_interleaved4 = groups == INTERLEAVED4_GROUPS
        self._layouts = {}
        self.register_buffer("action_group_flat", torch.tensor([i for g in groups for i in g]), persistent=True)
        self.register_buffer("action_group_sizes", torch.tensor([len(g) for g in groups]), persistent=True)
        self.register_buffer("tokenization_schema", torch.tensor([2, 2] if self.is_interleaved4 else [1, 2]), persistent=True)
        if self.is_interleaved4:
            self.register_buffer("action_group_streams", torch.tensor(self.group_stream_ids), persistent=True)
        self.register_buffer("original_order", torch.tensor(restore_order(groups)), persistent=False)
        for i, g in enumerate(groups):
            self.register_buffer(f"group_indices_{i}", torch.tensor(g), persistent=False)
        encoder = self.action_encoders["bimanual_nav"]
        decoder = self.action_decoders["bimanual_nav"]
        # New allocations do not perturb the shared post-construction RNG stream.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.action_inputs = nn.ModuleList()
            self.action_outputs = nn.ModuleList()
            for i, group in enumerate(groups):
                index = getattr(self, f"group_indices_{i}")
                inp = copy.deepcopy(encoder)
                inp.fc1 = nn.Linear(len(group), encoder.fc1.out_features,
                                    device=encoder.fc1.weight.device, dtype=encoder.fc1.weight.dtype)
                inp.fc1.weight.copy_(encoder.fc1.weight.index_select(1, index))
                inp.fc1.bias.copy_(encoder.fc1.bias)
                out = nn.Linear(dit_dim, len(group), device=decoder.weight.device, dtype=decoder.weight.dtype)
                out.weight.copy_(decoder.weight.index_select(0, index))
                out.bias.copy_(decoder.bias.index_select(0, index))
                # The joint encoder bank was frozen by the original constructor.
                # Copies are active action inputs and MUST be trainable.
                inp.requires_grad_(True)
                self.action_inputs.append(inp)
                self.action_outputs.append(out)
            # Keep original arm identity embeddings shared by state and actions.
            # Additional zero-initialized group offsets can learn joint/gripper
            # (or individual joint) identity without adding initial random noise.
            self.action_group_embed = nn.Parameter(torch.zeros(len(groups), dit_dim,
                                                    device=encoder.fc1.weight.device,
                                                    dtype=encoder.fc1.weight.dtype))
        for name in ("action_in_L", "action_in_R", "action_out_L", "action_out_R"):
            delattr(self, name)

    def token_layout(self, horizon):
        if horizon not in self._layouts:
            self._layouts[horizon] = layout(self.token_groups, horizon)
        return self._layouts[horizon]

    def attention_mask(self, gate, H, device):
        spec = self.token_layout(H)
        positions = torch.tensor(spec["positions"], device=device)
        arms = torch.tensor(spec["arms"], device=device)
        later = positions[None, :] > positions[:, None]
        other_arm = arms[:, None] != arms[None, :]
        return later.unsqueeze(0) | ((gate <= 0.5).view(-1, 1, 1) & other_arm.unsqueeze(0))

    def velocity(self, x, t, cond):
        dtype = next(self.dit.parameters()).dtype
        B, H, D = x.shape
        if D != 14 or cond["state"].shape != (B, 14):
            raise ValueError("Expected raw 14-D actions and two-arm 14-D state")
        x = x.to(dtype)
        state = cond["state"].to(dtype)
        one = torch.ones(B, 1, device=x.device, dtype=dtype)
        timing = stateless_norm(self.t_embedder(t.to(dtype))) + stateless_norm(cond["frequency"].to(dtype))
        global_adaln = self.adaln["bimanual_nav"](timing)
        state_tokens = (
            self.state_in_L(torch.cat([state[:, :7], one], -1))[:, None],
            self.state_in_R(torch.cat([state[:, 7:], one], -1))[:, None],
        )
        pieces = []
        for arm in (0, 1):
            arm_embed = self.stream_embed[arm].to(dtype)
            pieces.append(state_tokens[arm] + arm_embed)
            for i, group_arm in enumerate(self.group_stream_ids):
                if group_arm == arm:
                    index = getattr(self, f"group_indices_{i}")
                    pieces.append(self.action_inputs[i](x.index_select(-1, index))
                                  + arm_embed + self.action_group_embed[i].to(dtype))
        h = torch.cat(pieces, dim=1)
        spec = self.token_layout(H)
        positions = torch.tensor(spec["positions"], device=x.device)
        for block in self.dit:
            block.self_attn._duo_pos = positions
        mask = self.attention_mask(cond["gate"], H, x.device)
        for block in self.dit:
            h = block(h, timing, context=cond["context"].to(dtype),
                      custom_attn_mask=mask, global_adaln=global_adaln)
        grouped = torch.cat([out(h[:, start:stop]) for out, (start, stop)
                             in zip(self.action_outputs, spec["action_slices"])], dim=-1)
        return grouped.index_select(-1, self.original_order)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # During the inherited raw-head initialization these buffers do not yet
        # exist. Afterwards, same-shaped but differently routed weights must fail.
        if hasattr(self, "tokenization_schema"):
            names = ("tokenization_schema", "action_group_flat", "action_group_sizes")
            if self.is_interleaved4:
                names += ("action_group_streams",)
            for name in names:
                if name not in state_dict:
                    if strict:
                        raise ValueError(f"Checkpoint missing action-token contract: {name}")
                    continue
                expected = getattr(self, name).detach().cpu()
                actual = state_dict[name].detach().cpu()
                if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                    raise ValueError(f"Checkpoint action-token contract mismatch: {name}")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)
