"""CPU-only tests using the ACTUAL pinned SmolVLA attention implementation.
Tiny Llama layers replace model size, not the attention/cache/mask code path.
"""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import LlamaConfig, LlamaModel
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot_policy_smolvla_duo.configuration_smolvla_duo import SmolVLADuoConfig
from lerobot_policy_smolvla_duo.modeling_smolvla_duo import DuoVLAFlowMatching, SmolVLADuoPolicy, suffix_block_mask


def tiny_core():
    torch.manual_seed(37)
    text_cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                           vocab_size=40, attention_dropout=0., attention_bias=False)
    expert_cfg = copy.deepcopy(text_cfg)
    expert_cfg.hidden_size = 24
    backend = SmolVLMWithExpertModel.__new__(SmolVLMWithExpertModel)
    nn.Module.__init__(backend)
    backend.vlm = nn.Module()
    backend.vlm.config = SimpleNamespace(text_config=text_cfg)
    backend.vlm.model = nn.Module()
    backend.vlm.model.text_model = LlamaModel(text_cfg)
    backend.lm_expert = LlamaModel(expert_cfg)
    backend.lm_expert.embed_tokens = None
    for i in (1, 3):
        backend.lm_expert.layers[i].self_attn.k_proj = nn.Linear(16, 16, bias=False)
        backend.lm_expert.layers[i].self_attn.v_proj = nn.Linear(16, 16, bias=False)
    backend.num_vlm_layers = backend.num_expert_layers = 4
    backend.num_attention_heads = 4
    backend.num_key_value_heads = 2
    backend.self_attn_every_n_layers = 2
    backend.expert_hidden_size = 24
    backend.attention_mode = "cross_attn"
    backend.freeze_vision_encoder = backend.train_expert_only = False
    core = DuoVLAFlowMatching.__new__(DuoVLAFlowMatching)
    nn.Module.__init__(core)
    core.config = SmolVLADuoConfig(chunk_size=3, n_action_steps=3, num_steps=3, device="cpu",
                                  duo_gate_mode="open", train_state_proj=True)
    core.vlm_with_expert = backend
    core.state_proj = nn.Linear(32, 32)
    core.action_in_proj = nn.Linear(32, 24)
    core.action_out_proj = nn.Linear(24, 32)
    core.action_time_mlp_in = nn.Linear(48, 24)
    core.action_time_mlp_out = nn.Linear(24, 24)
    core.add_image_special_tokens = False
    core.prefix_length = 0
    core.init_duo()
    core.eval()
    return core


def fixtures():
    prefix = torch.randn(2, 5, 32)
    pad = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    att = torch.zeros_like(pad)
    x, state = torch.randn(2, 3, 14), torch.randn(2, 14)
    t = torch.tensor([.2, .8])
    return prefix, pad, att, x, t, state
