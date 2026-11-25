"""InterACT implementation used in the RoboTwin experiments (Lee et al., CoRL 2024).

The multitask policy adds a learned task token to the visual segment.
"""
import math

import torch
import torchvision
from torch import nn
from torchvision.ops import FrozenBatchNorm2d

D, HEADS, FF, DROP = 512, 8, 3200, 0.1
ARM, CHUNK, LATENT = 7, 50, 32


def enc_layer():
    return nn.TransformerEncoderLayer(D, HEADS, FF, DROP, activation="relu", batch_first=True)


def dec_layer():
    return nn.TransformerDecoderLayer(D, HEADS, FF, DROP, activation="relu", batch_first=True)


def sine_2d(h, w, device):
    """DETR sine positional encoding for an h x w feature map, flattened to (h*w, D)."""
    y = torch.arange(1, h + 1, device=device, dtype=torch.float32)[:, None].expand(h, w) / h * 2 * math.pi
    x = torch.arange(1, w + 1, device=device, dtype=torch.float32)[None, :].expand(h, w) / w * 2 * math.pi
    dim_t = 10000 ** (2 * (torch.arange(D // 2, device=device) // 2) / (D // 2))
    px, py = x[..., None] / dim_t, y[..., None] / dim_t
    px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), -1).flatten(2)
    py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), -1).flatten(2)
    return torch.cat((py, px), -1).reshape(h * w, D)


def sine_1d(n, device):
    pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, D, 2, device=device).float() * (-math.log(10000.0) / D))
    pe = torch.zeros(n, D, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class InterACT(nn.Module):
    def __init__(self, resnet_weights=None, n_cams=3, n_tasks=50):
        super().__init__()
        net = torchvision.models.resnet18(norm_layer=FrozenBatchNorm2d)
        if resnet_weights:
            net.load_state_dict(torch.load(resnet_weights, map_location="cpu", weights_only=True), strict=True)
        self.backbone = nn.Sequential(*list(net.children())[:-2])         # -> (512, 7, 7) for 224 x 224
        self.input_proj = nn.Conv2d(512, D, 1)
        self.cam_embed = nn.Parameter(torch.zeros(n_cams, D))
        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)
        self.joint_in = nn.ModuleList(nn.Linear(1, D) for _ in range(2))  # one token per joint
        self.joint_pos = nn.Parameter(torch.randn(2, ARM, D) * 0.02)
        self.task_embed = nn.Embedding(n_tasks + 1, D)
        self.latent_proj = nn.Linear(LATENT, D)
        self.extra_pos = nn.Parameter(torch.randn(2, D) * 0.02)           # task token, latent token
        self.cls_arm = nn.Parameter(torch.randn(2, ARM, D) * 0.02)        # 7 CLS tokens per arm
        self.cls_vis = nn.Parameter(torch.randn(5, D) * 0.02)             # 5 CLS tokens for visual features
        self.cls_pos = nn.Parameter(torch.randn(2 * ARM + 5, D) * 0.02)
        self.seg_layers = nn.ModuleList(enc_layer() for _ in range(3))    # segment-wise encoder
        self.cross_layers = nn.ModuleList(enc_layer() for _ in range(3))  # cross-segment encoder (CLS only)
        self.query = nn.Parameter(torch.randn(2, CHUNK, D) * 0.02)        # target tokens, one set per arm
        self.dec_pre = nn.ModuleList(nn.ModuleList(dec_layer() for _ in range(2)) for _ in range(2))
        self.dec_post = nn.ModuleList(nn.ModuleList(dec_layer() for _ in range(2)) for _ in range(2))
        self.sync = enc_layer()                                            # synchronization block
        self.arm_tag = nn.Parameter(torch.randn(2, D) * 0.02)             # tells the sync block which arm a token is
        self.action_out = nn.ModuleList(nn.Linear(D, ARM) for _ in range(2))
        # CVAE style encoder (ACT)
        self.cvae_cls = nn.Parameter(torch.randn(1, D) * 0.02)
        self.cvae_state = nn.Linear(2 * ARM, D)
        self.cvae_action = nn.Linear(2 * ARM, D)
        self.cvae_enc = nn.ModuleList(enc_layer() for _ in range(4))
        self.cvae_out = nn.Linear(D, 2 * LATENT)

    def visual_tokens(self, images):
        tokens = []
        for c, img in enumerate(images):
            feat = self.input_proj(self.backbone((img.float() / 255 - self.img_mean) / self.img_std))
            B, _, h, w = feat.shape
            tokens.append(feat.flatten(2).transpose(1, 2) + sine_2d(h, w, feat.device) + self.cam_embed[c])
        return torch.cat(tokens, 1)

    def posterior(self, state, actions, mask):
        B = state.shape[0]
        x = torch.cat([self.cvae_cls.expand(B, 1, D), self.cvae_state(state)[:, None], self.cvae_action(actions)], 1)
        x = x + sine_1d(x.shape[1], x.device)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=x.device), ~mask], 1)
        for layer in self.cvae_enc:
            x = layer(x, src_key_padding_mask=pad)
        mu, logvar = self.cvae_out(x[:, 0]).chunk(2, -1)
        return mu, logvar

    def forward(self, images, state, task, actions=None, mask=None):
        B = state.shape[0]
        if actions is not None:
            mu, logvar = self.posterior(state, actions, mask)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None
            z = torch.zeros(B, LATENT, device=state.device, dtype=state.dtype)
        arms = [self.joint_in[a](state[:, a * ARM:(a + 1) * ARM, None]) + self.joint_pos[a] for a in range(2)]
        vis = torch.cat([self.visual_tokens(images), (self.task_embed(task) + self.extra_pos[0])[:, None],
                         (self.latent_proj(z) + self.extra_pos[1])[:, None]], 1)
        segs = arms + [vis]
        cls = [self.cls_arm[0], self.cls_arm[1], self.cls_vis]
        cls = [c.expand(B, -1, -1) for c in cls]
        sizes = [c.shape[1] for c in cls]
        for seg_layer, cross_layer in zip(self.seg_layers, self.cross_layers):   # interleaved stacking
            out = [seg_layer(torch.cat([c, s], 1)) for c, s in zip(cls, segs)]
            cls = [o[:, :n] for o, n in zip(out, sizes)]
            segs = [o[:, n:] for o, n in zip(out, sizes)]
            joint_cls = cross_layer(torch.cat(cls, 1) + self.cls_pos)
            cls = list(joint_cls.split(sizes, 1))
        memory = [torch.cat([cls[0], segs[0], cls[1], cls[2], segs[2]], 1),   # arm 1: own joints, arm-2 CLS, visual
                  torch.cat([cls[1], segs[1], cls[0], cls[2], segs[2]], 1)]   # arm 2: own joints, arm-1 CLS, visual
        h = [self.query[a].expand(B, -1, -1) for a in range(2)]
        for a in range(2):
            for layer in self.dec_pre[a]:
                h[a] = layer(h[a], memory[a])
        shared = self.sync(torch.cat([h[0] + self.arm_tag[0], h[1] + self.arm_tag[1]], 1))
        h = list(shared.split(CHUNK, 1))
        for a in range(2):
            for layer in self.dec_post[a]:
                h[a] = layer(h[a], memory[a])
        pred = torch.cat([self.action_out[a](h[a]) for a in range(2)], -1)
        return pred, mu, logvar


def loss_fn(pred, actions, mask, mu, logvar, beta=10.0):
    w = mask[..., None].to(pred.dtype)
    l1 = ((pred - actions).abs() * w).sum() / (w.sum() * actions.shape[-1]).clamp_min(1)
    kl = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
    return l1 + beta * kl, l1, kl
