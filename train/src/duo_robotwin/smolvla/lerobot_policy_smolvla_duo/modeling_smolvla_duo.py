"""SmolVLA backbone with the archived Flower Large shared-Duo information flow.

Prefix: all baseline cameras + language, NO proprioception.
Suffix: [own state L, H action L, own state R, H action R].
One pretrained expert processes both streams with time-causal attention and a
repeated arm time axis. The experiment uses a constant open gate. The prefix
cannot read suffix states or actions.
SmolVLA's time MLP, interleaved attention and noise->data flow convention remain.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_model
from lerobot.configs import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy, VLAFlowMatching, create_sinusoidal_pos_embedding, make_att_2d_masks,
)
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from .configuration_smolvla_duo import SmolVLADuoConfig
from .training100k import apply_precision_phase, transition_after15000

ARM = 7
DUO_MODULES = ("action_in_L", "action_in_R", "action_out_L", "action_out_R", "state_in_L", "state_in_R", "stream_embed")


def suffix_block_mask(gate, horizon):
    """True=visible; complement of the frozen Flower attention_mask method.

    State is position 0, actions are positions 1..H on BOTH arms. Binary closed
    gates are supported here only to test the standard mask's isolation rule;
    the policy/configuration always supplies an open gate.
    """
    if gate.ndim != 1 or not torch.isfinite(gate).all() or not ((gate == 0) | (gate == 1)).all():
        raise ValueError("gate must be a finite binary vector [B]")
    size = horizon + 1
    mask = torch.zeros(len(gate), 2 * size, 2 * size, dtype=torch.bool, device=gate.device)
    pos = torch.arange(size, device=gate.device)
    visible = pos[None, :] <= pos[:, None]
    mask[:, :size, :size] = visible
    mask[:, size:, size:] = visible
    cross = visible[None] & gate[:, None, None].bool()
    mask[:, :size, size:] = cross
    mask[:, size:, :size] = cross
    return mask


def suffix_positions(prefix_pad, horizon):
    """Common prefix offset preserves SmolVLA's prefix/suffix RoPE convention.

    Repeating the time axis preserves Flower's equal positions for equal arm
    times. SmolVLA cross-attention subtracts this common offset internally.
    """
    pos = torch.arange(horizon + 1, device=prefix_pad.device).repeat(2)
    return prefix_pad.long().sum(1, keepdim=True) + pos[None]


class DuoVLAFlowMatching(VLAFlowMatching):
    def init_duo(self):
        width = self.action_in_proj.out_features
        kw = dict(device=self.action_in_proj.weight.device, dtype=self.action_in_proj.weight.dtype)
        for side in ("L", "R"):
            setattr(self, f"action_in_{side}", nn.Linear(ARM, width, **kw))
            setattr(self, f"action_out_{side}", nn.Linear(width, ARM, **kw))
            state = nn.Linear(ARM + 1, width, **kw)
            nn.init.zeros_(state.weight)
            nn.init.zeros_(state.bias)
            state.requires_grad_(self.config.train_state_proj)
            setattr(self, f"state_in_{side}", state)
        self.stream_embed = nn.Parameter(torch.empty(2, width, **kw))
        nn.init.normal_(self.stream_embed, std=0.02)
        self.init_duo_from_base()
        # Retain original projections ONLY for strict base-checkpoint conversion.
        for module in (self.state_proj, self.action_in_proj, self.action_out_proj):
            module.requires_grad_(False)

    @torch.no_grad()
    def init_duo_from_base(self):
        for side, start in (("L", 0), ("R", ARM)):
            pin, pout = getattr(self, f"action_in_{side}"), getattr(self, f"action_out_{side}")
            pin.weight.copy_(self.action_in_proj.weight[:, start:start + ARM])
            pin.bias.copy_(self.action_in_proj.bias)
            pout.weight.copy_(self.action_out_proj.weight[start:start + ARM])
            pout.bias.copy_(self.action_out_proj.bias[start:start + ARM])

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state=None):
        # Reuse exact image/language preprocessing. Upstream appends ONE state
        # token last when prefix_length <= 0; discard that token before ANY attention.
        # Dummy zeros ensure even accidental inspection cannot expose raw state.
        dummy = torch.zeros(lang_tokens.shape[0], self.config.max_state_dim,
                            device=lang_tokens.device, dtype=self.state_proj.weight.dtype)
        embs, pads, att = super().embed_prefix(images, img_masks, lang_tokens, lang_masks, dummy)
        return embs[:, :-1], pads[:, :-1], att[:, :-1]

    def embed_suffix_duo(self, x_t, timestep, state):
        if state.ndim != 2 or state.shape[-1] != 14 or x_t.shape[1:] != (self.config.chunk_size, 14):
            raise ValueError("Expected state [B,14] and actions [B,H,14]")
        width = self.action_in_L.out_features
        time = create_sinusoidal_pos_embedding(timestep, width, self.config.min_period,
                                               self.config.max_period, device=x_t.device)
        pieces = []
        for i, side in enumerate(("L", "R")):
            pin = getattr(self, f"action_in_{side}")
            a = pin(x_t[..., i * ARM:(i + 1) * ARM].to(pin.weight.dtype))
            t = time.to(a.dtype)[:, None].expand_as(a)
            a = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(torch.cat([a, t], -1))))
            ps = getattr(self, f"state_in_{side}")
            own = state[:, i * ARM:(i + 1) * ARM]
            # v1 has one own-arm presence flag, always present (no g3 masking).
            s = ps(torch.cat([own, torch.ones_like(own[:, :1])], -1).to(ps.weight.dtype))[:, None]
            embedding = self.stream_embed[i].to(a.dtype)[None, None]
            pieces += [s + embedding, a + embedding]
        suffix = torch.cat(pieces, 1)
        return suffix, torch.ones(suffix.shape[:2], dtype=torch.bool, device=suffix.device)

    def split_out(self, suffix):
        h = self.config.chunk_size
        left = self.action_out_L(suffix[:, 1:h + 1].to(self.action_out_L.weight.dtype))
        right = self.action_out_R(suffix[:, h + 2:2 * h + 2].to(self.action_out_R.weight.dtype))
        return torch.cat([left, right], -1).float()

    def velocity_full(self, prefix, prefix_pad, prefix_att, x_t, time, state, gate):
        suffix, suffix_pad = self.embed_suffix_duo(x_t, time, state)
        b, p = prefix_pad.shape
        s = suffix.shape[1]
        mask = torch.zeros(b, p + s, p + s, dtype=torch.bool, device=x_t.device)
        mask[:, :p, :p] = make_att_2d_masks(prefix_pad, prefix_att)
        mask[:, p:, :p] = prefix_pad[:, None, :]
        mask[:, p:, p:] = suffix_block_mask(gate, self.config.chunk_size)
        positions = torch.cat([prefix_pad.long().cumsum(1) - 1,
                               suffix_positions(prefix_pad, self.config.chunk_size)], 1)
        (_, out), _ = self.vlm_with_expert.forward(
            attention_mask=mask, position_ids=positions, inputs_embeds=[prefix, suffix],
            past_key_values=None, use_cache=False, fill_kv_cache=False)
        return self.split_out(out)

    def cache_prefix(self, prefix, prefix_pad, prefix_att):
        _, cache = self.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(prefix_pad, prefix_att),
            position_ids=prefix_pad.long().cumsum(1) - 1,
            inputs_embeds=[prefix, None], past_key_values=None, use_cache=True, fill_kv_cache=True)
        return cache

    def velocity_cached(self, prefix_pad, cache, x_t, time, state, gate):
        suffix, suffix_pad = self.embed_suffix_duo(x_t, time, state)
        mask = torch.cat([prefix_pad[:, None, :].expand(-1, suffix.shape[1], -1),
                          suffix_block_mask(gate, self.config.chunk_size)], -1)
        positions = suffix_positions(prefix_pad, self.config.chunk_size)
        (_, out), _ = self.vlm_with_expert.forward(
            attention_mask=mask, position_ids=positions, inputs_embeds=[None, suffix],
            past_key_values=cache, use_cache=True, fill_kv_cache=False)
        return self.split_out(out)

    def forward_duo(self, images, img_masks, tokens, masks, state, actions, gate, noise=None, time=None):
        if noise is None:
            # Keep the baseline RNG draw shape; only the first 14 physical dimensions are used.
            noise = self.sample_noise((*actions.shape[:2], self.config.max_action_dim), actions.device)
        noise = noise[..., :14]
        if noise.shape != actions.shape:
            raise ValueError("Noise/action shapes differ")
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)
        xt = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        prefix, pad, att = self.embed_prefix(images, img_masks, tokens, masks)
        velocity = self.velocity_full(prefix, pad, att, xt, time, state, gate)
        return F.mse_loss(velocity, noise - actions, reduction="none")

    @torch.no_grad()
    def sample_actions_duo(self, images, img_masks, tokens, masks, state, gate, noise=None):
        if noise is None:
            noise = self.sample_noise((len(state), self.config.chunk_size, self.config.max_action_dim), state.device)
        xt = noise[..., :14].clone()
        if xt.shape != (len(state), self.config.chunk_size, 14):
            raise ValueError("Invalid sampling noise shape")
        prefix, pad, att = self.embed_prefix(images, img_masks, tokens, masks)
        cache = self.cache_prefix(prefix, pad, att) if self.config.use_cache else None
        dt = -1.0 / self.config.num_steps
        for step in range(self.config.num_steps):
            t = torch.full((len(state),), 1 + step * dt, dtype=torch.float32, device=state.device)
            if cache is None:
                v = self.velocity_full(prefix, pad, att, xt, t, state, gate)
            else:
                v = self.velocity_cached(pad, cache, xt, t, state, gate)
            xt = xt + dt * v
        return xt


class SmolVLADuoPolicy(SmolVLAPolicy):
    config_class = SmolVLADuoConfig
    name = "smolvla_duo"

    def __init__(self, config, dataset_stats=None, checkpoint_stats=False, **kwargs):
        super().__init__(config, **kwargs)
        if config.action_feature.shape != (14,) and list(config.action_feature.shape) != [14]:
            raise ValueError("Only the RoboTwin 14D action layout is supported")
        if list(config.input_features[OBS_STATE].shape) != [14]:
            raise ValueError("Only the RoboTwin 14D state layout is supported")
        # Baseline load_vlm_weights=True loads the VLM in bf16. Reconstruct its
        # architecture locally and preserve that dtype before loading the full checkpoint.
        self.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
        self.model.__class__ = DuoVLAFlowMatching
        self.model.init_duo()
        apply_precision_phase(self, config.duo_precision_phase)
        self.reset()

    def transition_after15000(self, optimizer, completed_updates):
        return transition_after15000(self, optimizer, completed_updates)

    def reset(self):
        super().reset()

    def _gate(self, state, actions=None):
        if self.config.duo_gate_mode != "open":
            raise ValueError("The Flower standard experiment requires gate=open")
        return torch.ones(len(state), dtype=torch.float32, device=state.device)

    def forward(self, batch, noise=None, time=None, reduction="mean"):
        if reduction not in ("mean", "none"):
            raise ValueError(reduction)
        images, masks = self.prepare_images(batch)
        state, actions = self.prepare_state(batch)[..., :14], batch[ACTION]
        if "action_is_pad" not in batch:
            raise ValueError("Training requires action_is_pad, including all-valid batches")
        pad = batch["action_is_pad"].bool()
        if pad.shape != actions.shape[:2] or actions.shape[1:] != (self.config.chunk_size, 14):
            raise ValueError("Invalid action or padding shape")
        gate = self._gate(state)
        losses = self.model.forward_duo(images, masks, batch[OBS_LANGUAGE_TOKENS],
                    batch[OBS_LANGUAGE_ATTENTION_MASK], state, actions, gate, noise, time)
        valid = (~pad).unsqueeze(-1)
        weighted = losses * valid
        counts = valid.sum((1, 2)) * 14
        per_sample = weighted.sum((1, 2)) / counts.clamp_min(1)
        loss = per_sample if reduction == "none" else weighted.sum() / counts.sum().clamp_min(1)
        return loss, {"loss": float(weighted.sum().detach() / counts.sum().clamp_min(1)),
                      "gate_fraction": float(gate.mean()), "valid_fraction": float(valid.float().mean())}

    def _get_action_chunk(self, batch, noise=None, **kwargs):
        if kwargs:
            raise ValueError(f"Unsupported inference options: {sorted(kwargs)}")
        images, masks = self.prepare_images(batch)
        state = self.prepare_state(batch)[..., :14]
        gate = self._gate(state)
        return self.model.sample_actions_duo(images, masks, batch[OBS_LANGUAGE_TOKENS],
                    batch[OBS_LANGUAGE_ATTENTION_MASK], state, gate, noise)

    @classmethod
    def from_pretrained(cls, pretrained_name_or_path, *, config=None, **kwargs):
        path = Path(pretrained_name_or_path)
        if not path.is_dir():
            raise ValueError("Use a local, pinned checkpoint directory")
        source_type = json.loads((path / "config.json").read_text())["type"]
        if config is None:
            config = PreTrainedConfig.from_pretrained(path, local_files_only=True)
        if not isinstance(config, SmolVLADuoConfig):
            raise ValueError("Base conversion requires an explicit SmolVLADuoConfig")
        if source_type not in ("smolvla", "smolvla_duo"):
            raise ValueError(f"Cannot load checkpoint type {source_type}")
        if source_type == "smolvla" and config.duo_precision_phase != "initial":
            raise ValueError("Original SmolVLA initialization must use the initial precision phase")
        ctor_kwargs = {k: kwargs[k] for k in ("dataset_stats",) if k in kwargs}
        model = cls(config, checkpoint_stats=(source_type == "smolvla_duo"), **ctor_kwargs)
        if source_type == "smolvla_duo":
            # load_state_dict otherwise casts into the constructor's dtype.
            # Refuse a precision-regime mismatch until an explicit serialized
            # dtype policy reconstructs it (required for the 100k baseline).
            current = model.state_dict()
            with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
                wrong_dtype = {k: (str(checkpoint.get_tensor(k).dtype), str(current[k].dtype))
                               for k in checkpoint.keys() if k in current
                               and checkpoint.get_tensor(k).dtype != current[k].dtype}
            if wrong_dtype:
                raise RuntimeError(f"Checkpoint dtype mismatch; explicit precision configuration required: {wrong_dtype}")
        missing, unexpected = load_model(model, str(path / "model.safetensors"), strict=False, device="cpu")
        allowed = {k for k in model.state_dict() if
                   k.startswith("model.") and k.split(".")[1] in DUO_MODULES}
        if unexpected or (source_type == "smolvla_duo" and missing) or (set(missing) - allowed):
            raise RuntimeError(f"Strict checkpoint load failed: missing={sorted(missing)} unexpected={sorted(unexpected)}")
        if source_type == "smolvla":
            if set(missing) != allowed:
                raise RuntimeError("Base checkpoint contains a partial/mislabeled Duo state")
            model.model.init_duo_from_base()  # AFTER loading the pretrained projections
        model.to(config.device)
        model.eval()
        return model
