
"""Run the staged FLOWER attention compatibility recheck from the release root."""
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))

import torch
from torch.nn import functional as F
from flower.models.networks.transformers import FlowerAttention, apply_rotary_pos_emb
from independent_training_smoke import model_checks


def causal_parity():
    torch.manual_seed(77)
    for rope in (False, True):
        attention = FlowerAttention(32, 4, use_rope=rope, max_seq_len=64).eval()
        for count in (1, 7, 50):
            x = torch.randn(2, count, 32, requires_grad=True)
            q, k, v = attention.qkv(x).reshape(2, count, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = attention.q_norm(q), attention.k_norm(k)
            if rope:
                q, k = apply_rotary_pos_emb(q, k, attention.cos, attention.sin)
            reference = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attention.scale)
            reference = attention.proj(reference.transpose(1, 2).reshape(2, count, 32))
            output = attention(x, is_causal=True)
            blocked = torch.ones(count, count, dtype=torch.bool).triu(1).expand(2, -1, -1)
            explicit = attention(x, custom_attn_mask=blocked, is_causal=False)
            torch.testing.assert_close(output, reference, atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(output, explicit, atol=2e-7, rtol=2e-6)
            if count > 1:
                for probe in (0, count // 2):
                    grad, = torch.autograd.grad(output[:, probe].square().sum(), x, retain_graph=True)
                    assert grad[:, :probe+1].abs().max() > 0
                    assert not grad[:, probe+1:].any(), (rope, count, probe, "causality broken")
                noncausal = attention(x, is_causal=False)
                gradient, = torch.autograd.grad(noncausal[:, 0].square().sum(), x)
                assert gradient[:, 1:].abs().max() > 0, "sensitivity check failed"
    print("Actual FLOWER attention: explicit/implicit causal parity and zero future gradient at T=1, 7, 50")


if __name__ == "__main__":
    causal_parity()
    # Deliberately fail if any Duo or RoboDojo dynamic route reaches the changed legacy method.
    with patch.object(FlowerAttention, "forward", side_effect=AssertionError("Reached changed FlowerAttention.forward")):
        model_checks()
    print("Shared, grouped, legacy and separate Duo plus both RoboDojo variants use their expected attention paths")

