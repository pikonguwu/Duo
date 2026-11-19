"""
FLOWER VLA adapted to a bimanual joint-position robot (PiPER-X, 14-D) on LeRobot data.

Differences from the author's FLOWERVLA (flower/models/flower.py):
  * action type fixed to 2 ('bimanual_nav', 16 slots) - our 14-D action is zero-padded to 16.
    Passing action_type with shape (B,) fixes the 3-D mask indexing bug in encode_proprio.
  * proprio (14-D state, padded to 16) goes through the author's bimanual proprio MLP (use_proprio=True).
  * encode_observations takes a flat batch {rgb_static, rgb_gripper, proprio, lang_text}.
  * masked flow-matching loss (padded chunk tail is ignored).
  * frozen-VLM mode runs the VLM under no_grad in eval mode (deterministic features, no activations kept).
  * optional partial load of the author's OXE-pretrained checkpoint: DiT blocks / action encoders /
    AdaLN / embedders are loaded, anything with a shape mismatch (cond_linear, cond_norm: Florence-2-large
    d_model=1024 vs base 768) or belonging to the VLM is skipped and reported.
  * unused action-space modules (joint_single, eef_delta) are frozen so DDP does not see unused params.
"""
import functools
import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flower.models.flower import FLOWERVLA
from flower.models.utils import generate_policy_prompt

BIMANUAL_TYPE = 2
BIMANUAL_SLOTS = 16
LEFT_DIMS = list(range(0, 7))       # left joints 1-6 + left gripper
RIGHT_DIMS = list(range(7, 14))
# the two padding slots of the 16-wide bimanual proprio carry "this arm's inputs were masked" flags
FLAG_LEFT_MASKED, FLAG_RIGHT_MASKED = 14, 15


class FlowerBimanual(FLOWERVLA):
    def __init__(self, vlm_path: str, action_dim: int = 14, state_dim: int = 14, chunk: int = 50,
                 freeze_vlm: bool = False, freeze_vision_tower: bool = False, use_proprio: bool = True,
                 proprio_dropout: float = 0.1, token_dropout: float = 0.1, dit_dim: int = 1024,
                 n_layers: int = 12, n_heads: int = 16, num_sampling_steps: int = 4,
                 sampling_type: str = "uniform", control_hz: float = 30.0,
                 robot_name: str = "PiPER-X", action_space_desc: str = "Joint Position",
                 attn_pdrop=0.1, resid_pdrop=0.1, mlp_pdrop=0.1, query_seq_len: int = 100,
                 rope_theta: float = 1000.0):
        assert action_dim <= BIMANUAL_SLOTS and state_dim <= BIMANUAL_SLOTS
        super().__init__(
            vlm_path=vlm_path, freeze_florence=freeze_vlm, freeze_vision_tower=freeze_vision_tower,
            vlm_prompt_style="default", token_dropout=token_dropout,
            multistep=chunk, num_sampling_steps=num_sampling_steps, lowdim_obs_dim=state_dim,
            action_dim=BIMANUAL_SLOTS, act_window_size=chunk,
            use_second_view=True, second_view_key="rgb_gripper", action_type_adaln=True,
            use_causal_attention=True, use_cross_attn=True, use_adaln_cond=False, use_readout_token=False,
            use_proprio=use_proprio, return_act_chunk=True,
            sampling_type=sampling_type, dit_dim=dit_dim, n_heads=n_heads, n_layers=n_layers,
            attn_pdrop=attn_pdrop, resid_pdrop=resid_pdrop, mlp_pdrop=mlp_pdrop,
            use_rope=True, use_nope=False, query_seq_len=max(query_seq_len, chunk), rope_theta=rope_theta,
            optimizer_type="adamw", optimizer=None, lr_scheduler=None, load_pretrained=False,
        )
        self.real_action_dim = action_dim
        self.real_state_dim = state_dim
        self.chunk = chunk
        self.freeze_vlm = freeze_vlm
        self.control_hz = control_hz
        self.proprio_dropout = proprio_dropout
        self.format_instruction = functools.partial(
            generate_policy_prompt, robot_name=robot_name, action_space=action_space_desc,
            num_arms="2", prompt_style="minimal")
        # freeze unused action-space heads (keeps DDP happy, keeps optimizer clean)
        for name in ("joint_single", "eef_delta"):
            for mod in (self.action_encoders, self.action_decoders, self.adaln,
                        getattr(self, "proprio_encoders", None)):
                if mod is not None and name in mod:
                    for p in mod[name].parameters():
                        p.requires_grad = False
        if freeze_vlm:
            for p in self.vlm.parameters():
                p.requires_grad = False
        # Florence-2 was trained with ImageNet normalisation
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    # ------------------------------------------------------------------ mode handling
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vlm:
            self.vlm.eval()  # deterministic features when frozen
        return self

    def param_groups(self, lr_head: float, lr_vlm: float, wd_head: float, wd_vlm: float):
        no_decay = ("bias", "norm", "layernorm", "ln", "embed")
        groups = {("vlm", True): [], ("vlm", False): [], ("head", True): [], ("head", False): []}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            part = "vlm" if n.startswith("vlm.") else "head"
            decay = not any(k in n.lower() for k in no_decay)
            groups[(part, decay)].append(p)
        out = []
        for (part, decay), ps in groups.items():
            if not ps:
                continue
            out.append({"params": ps, "lr": lr_head if part == "head" else lr_vlm,
                        "weight_decay": (wd_head if part == "head" else wd_vlm) if decay else 0.0,
                        "name": f"{part}_{'decay' if decay else 'nodecay'}"})
        return out

    def count_params(self):
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        vlm = sum(p.numel() for p in self.vlm.parameters())
        return {"total": tot, "trainable": tr, "vlm": vlm, "head": tot - vlm}

    # ------------------------------------------------------------------ pretrained head
    def load_pretrained_head(self, path: str) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        sd = ckpt.get("state_dict", ckpt)
        own = self.state_dict()
        keep, skipped_vlm, mismatch, unknown = {}, 0, [], []
        for k, v in sd.items():
            nk = k.replace("agent.", "")
            nk = nk.replace(".mlp.c_fc1.", ".mlp.fc1.").replace(".mlp.c_fc2.", ".mlp.fc2.").replace(".mlp.c_proj.", ".mlp.proj.")
            if nk.startswith("vlm.") or nk.startswith("prompt_embeds"):
                skipped_vlm += 1
                continue
            if nk.endswith((".cos", ".sin", ".q_cos", ".q_sin", ".k_cos", ".k_sin")):
                continue  # RoPE tables are recomputed from config
            if nk not in own:
                unknown.append(nk)
                continue
            if tuple(own[nk].shape) != tuple(v.shape):
                mismatch.append((nk, tuple(v.shape), tuple(own[nk].shape)))
                continue
            keep[nk] = v
        missing, unexpected = self.load_state_dict(keep, strict=False)
        head_missing = [m for m in missing if not m.startswith("vlm.")]
        dit_total = sum(1 for k in own if k.startswith("dit."))
        dit_loaded = sum(1 for k in keep if k.startswith("dit."))
        rep = {"loaded": len(keep), "skipped_vlm": skipped_vlm, "shape_mismatch": mismatch,
               "unknown_keys": unknown[:20], "head_missing": head_missing[:40],
               "dit_loaded": f"{dit_loaded}/{dit_total}"}
        return rep

    # ------------------------------------------------------------------ observation encoding
    def _prep_images(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 (B,3,H,W) or float in [0,1] -> normalized float."""
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        return (x - self.img_mean) / self.img_std

    def _vlm_features(self, rgb_static, rgb_gripper, prompts: List[str]):
        default_type = next(self.dit.parameters()).dtype
        B = rgb_static.shape[0]
        f1 = self.vlm._encode_image(rgb_static.to(default_type))
        f2 = self.vlm._encode_image(rgb_gripper.to(default_type))
        image_features = torch.cat([f1, f2], dim=1)
        text_embeds = self._get_text_embeddings(prompts, image_features.device).to(image_features.dtype)
        task_prompt = self.prompt_embeds.expand(B, -1, -1).to(image_features.device, image_features.dtype)
        merged = torch.cat([image_features, task_prompt, text_embeds], dim=1)
        attn = torch.ones(merged.shape[:2], device=merged.device)
        return self.vlm.get_encoder()(inputs_embeds=merged, attention_mask=attn).last_hidden_state

    def encode_observations(self, batch: Dict) -> Dict:
        """batch may carry `arm_keep` (B,) long: 0 = both arms visible, 1 = keep LEFT only (right camera blanked,
        right state zeroed, flag set), 2 = keep RIGHT only. Forces a_L = f(left inputs), a_R = g(right inputs)."""
        device = self.device
        keep = batch.get("arm_keep")
        rgb_s_raw = batch["rgb_static"].to(device, non_blocking=True)
        rgb_g_raw = batch["rgb_gripper"].to(device, non_blocking=True)
        if keep is not None:
            keep = keep.to(device)
            k = keep.view(-1, 1, 1, 1)
            rgb_s_raw = torch.where(k == 2, torch.zeros_like(rgb_s_raw), rgb_s_raw)   # left cam blanked
            rgb_g_raw = torch.where(k == 1, torch.zeros_like(rgb_g_raw), rgb_g_raw)   # right cam blanked
        rgb_s = self._prep_images(rgb_s_raw)
        rgb_g = self._prep_images(rgb_g_raw)
        prompts = [self.format_instruction(t) for t in batch["lang_text"]]
        if self.freeze_vlm:
            with torch.no_grad():
                feats = self._vlm_features(rgb_s, rgb_g, prompts)
        else:
            feats = self._vlm_features(rgb_s, rgb_g, prompts)
        feats = self.vlm_token_dropout(feats)
        B = feats.shape[0]
        # 1-D input -> (B, dit_dim): the author's (B,1,1) input breaks encode_proprio (3-D after squeeze)
        freq = self.frequency_embedder(torch.full((B,), float(self.control_hz), device=device))
        proprio = None
        if self.use_proprio:
            p = batch["proprio"].to(device, non_blocking=True).float()
            p = F.pad(p, (0, BIMANUAL_SLOTS - p.shape[-1]))
            if keep is not None:
                kl = (keep == 2).float().view(-1, 1)      # left masked
                kr = (keep == 1).float().view(-1, 1)      # right masked
                p[:, LEFT_DIMS] = p[:, LEFT_DIMS] * (1 - kl)
                p[:, RIGHT_DIMS] = p[:, RIGHT_DIMS] * (1 - kr)
                p[:, FLAG_LEFT_MASKED] = kl[:, 0]
                p[:, FLAG_RIGHT_MASKED] = kr[:, 0]
            if self.training and self.proprio_dropout > 0:
                drop = (torch.rand(B, 1, device=device) > self.proprio_dropout).float()
                p[:, :14] = p[:, :14] * drop            # flags survive proprio dropout
            proprio = p
        return {
            "features": feats,
            "frequency_embeds": freq,
            "action_space_embeds": None,
            "action_type": torch.full((B,), BIMANUAL_TYPE, device=device, dtype=torch.long),
            "proprio": proprio,
            "attention_mask": None,
        }

    def encode_proprio(self, proprio: torch.Tensor, action_type: torch.Tensor, output_shape) -> torch.Tensor:
        """All samples are bimanual -> plain MLP call (the author's masked index-put breaks under autocast)."""
        dtype = next(self.dit.parameters()).dtype
        return self.proprio_encoders["bimanual_nav"](proprio.to(dtype))

    # ------------------------------------------------------------------ loss / sampling
    def flow_loss(self, cond: Dict, actions: torch.Tensor, mask: torch.Tensor = None, dim_mask: torch.Tensor = None):
        """actions: (B,H,Da) normalized; mask: (B,H) valid steps; dim_mask: (B,Da) which action dims are
        supervised (0 for the arm whose inputs were masked - its action is unpredictable from what is left)."""
        dtype = next(self.dit.parameters()).dtype
        B, H, Da = actions.shape
        x1 = F.pad(actions.to(dtype), (0, BIMANUAL_SLOTS - Da))
        device = x1.device
        if dim_mask is not None:
            # the hidden arm's target is removed from the noisy input too, so its ground truth cannot leak into the
            # kept arm's prediction through the joint action token (its dims become pure noise, loss weight 0)
            x1 = x1 * F.pad(dim_mask.to(device, dtype), (0, BIMANUAL_SLOTS - Da)).unsqueeze(1)
        if self.sampling_type == "ln":
            t = torch.sigmoid(torch.randn((B,), device=device)).clamp(max=0.999)
        elif self.sampling_type == "pi_zero":
            t = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(device).clamp(max=0.999)
        else:  # stratified uniform (author default for fine-tuning)
            t = (torch.rand(1, device=device) + torch.arange(B, device=device) / B) % (1 - 1e-5)
        t = t.to(dtype)
        texp = t.view(B, 1, 1)
        z1 = torch.randn_like(x1)
        zt = (1 - texp) * x1 + texp * z1
        v = self.dit_forward(zt, t, cond)
        diff = (z1 - x1) - v
        w = torch.zeros(B, H, BIMANUAL_SLOTS, device=device, dtype=dtype)
        w[:, :, :Da] = 1.0
        if dim_mask is not None:
            w[:, :, :Da] = w[:, :, :Da] * dim_mask.to(device, dtype).unsqueeze(1)
        if mask is not None:
            w = w * mask.to(device, dtype).unsqueeze(-1)
        loss = (diff.float() ** 2 * w.float()).sum() / w.float().sum().clamp(min=1.0)
        return loss

    @torch.no_grad()
    def sample(self, cond: Dict, steps: int = None) -> torch.Tensor:
        """Euler sampling -> (B,H,Da) normalized actions in [-1,1]."""
        steps = steps or self.num_sampling_steps
        dtype = next(self.dit.parameters()).dtype
        B = cond["features"].shape[0]
        z = torch.randn(B, self.chunk, BIMANUAL_SLOTS, device=cond["features"].device, dtype=dtype)
        dt = 1.0 / steps
        for i in range(steps, 0, -1):
            t = torch.full((B,), i / steps, device=z.device, dtype=dtype)
            z = z - dt * self.dit_forward(z, t, cond)
        return z.clamp(-1, 1)[:, :, :self.real_action_dim]

    @torch.no_grad()
    def predict(self, batch: Dict, steps: int = None) -> torch.Tensor:
        return self.sample(self.encode_observations(batch), steps)


def gpu_augment(rgb: torch.Tensor, pad: int = 8, brightness: float = 0.2, contrast: float = 0.2,
                generator=None) -> torch.Tensor:
    """Batched train-time augmentation on GPU: random shift (replicate pad + crop, as FLOWER's
    RandomShiftsAug) + brightness/contrast jitter. Input uint8 or float[0,1] (B,3,S,S); returns float[0,1]."""
    if rgb.dtype == torch.uint8:
        rgb = rgb.float().div_(255.0)
    n, c, h, w = rgb.shape
    if pad > 0:
        x = F.pad(rgb, (pad, pad, pad, pad), mode="replicate")
        eps = 1.0 / (h + 2 * pad)
        ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=rgb.device, dtype=rgb.dtype)[:h]
        ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        grid = torch.cat([ar, ar.transpose(1, 0)], dim=2).unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(0, 2 * pad + 1, size=(n, 1, 1, 2), device=rgb.device, generator=generator).to(rgb.dtype)
        shift *= 2.0 / (h + 2 * pad)
        rgb = F.grid_sample(x, grid + shift, padding_mode="zeros", align_corners=False)
    if brightness > 0:
        b = 1.0 + (torch.rand(n, 1, 1, 1, device=rgb.device, generator=generator) * 2 - 1) * brightness
        rgb = rgb * b
    if contrast > 0:
        m = rgb.mean(dim=(1, 2, 3), keepdim=True)
        cf = 1.0 + (torch.rand(n, 1, 1, 1, device=rgb.device, generator=generator) * 2 - 1) * contrast
        rgb = (rgb - m) * cf + m
    return rgb.clamp_(0.0, 1.0)
