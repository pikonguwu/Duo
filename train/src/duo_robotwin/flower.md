# FLOWER and Ablations on RoboTwin 2.0

## Training prerequisites

Run from `train/` after installing the [package](../../README.md) with PyTorch 2.7.1 and torchvision 0.22.1 for your CUDA environment. Supply a local `microsoft/Florence-2-large` snapshot and the released FLOWER pretrained action-head weights (`360000_model_weights.pt`).

## RoboTwin 2.0

Prepare the 2,500 clean demonstrations in the frame cache format described in [RoboTwin data](data.md). FLOWER, FLOWER-Duo, and all ablation variants share the same RoboTwin 2.0 training configuration (global batch 512, 20,000 updates, AdamW, peak LR $4\times 10^{-4}$ for the action head and $8\times 10^{-5}$ for the VLM backbone, cosine schedule decaying to 10% of peak with 500 warmup updates, weight decay 0.01, gradient clipping 1.0, BF16 AMP, action chunk 50, seed 42), and we evaluate the final checkpoint (`last_inference.pt`).

```bash
torchrun --standalone --nproc-per-node=8 -m duo_robotwin.train \
  --variant physical7 --cache /path/to/clean2500-cache \
  --florence /path/to/Florence-2-large \
  --pretrained-head /path/to/360000_model_weights.pt \
  --microbatch 32 --activation-checkpointing --out runs/robotwin-duo
```

Use `--variant` to select the policy or ablation variant:

| Identifier | Action grouping | State grouping | Action expert |
|---|---|---|---|
| `physical7` | 7+7 by arm (FLOWER-Duo) | 7+7 by arm | Shared |
| `single14` | 14-D joint token (FLOWER) | 14-D joint vector | Shared |
| `joint12_gripper2` | 12 joints + 2 grippers | 12+2 | Shared |
| `semantic4` | 6+6+1+1 (within-arm) | 7+7 by arm | Shared |
| `scalar14` | $14 \times 1$ (per-dimension) | 7+7 by arm | Shared |
| `separate_heads` | 7+7 by arm (separate action) | 7+7 by arm | One per arm |

## Test-time cross-arm attention ablation

For the `w/o cross-arm attn.` ablation, load the trained `physical7` final checkpoint with `gate="closed"`, which masks cross-arm self-attention while keeping observation cross-attention enabled (`gate="open"` is the standard FLOWER-Duo model):

```python
import torch
from duo_robotwin.policies import make_policy

checkpoint = torch.load("runs/robotwin-duo/last_inference.pt", map_location="cpu",
                        weights_only=False)
assert checkpoint["config"]["variant"] == "physical7"
torch.manual_seed(checkpoint["config"]["seed"])
policy = make_policy("physical7", "/path/to/Florence-2-large", gate="closed")
policy.load_state_dict(checkpoint["model"], strict=True)
policy.eval()
```

## Task groups and compute

The 50 RoboTwin 2.0 tasks are grouped into one arm (27), arms in turn (13), and arms together (10). Recompute group success rates from `train/` with:

```bash
python -m duo_robotwin.evaluation.group_results src/duo_robotwin/results/flower_by_task.csv
```

Action-head GFLOPs per chunk for token granularity are recorded in [token_compute.csv](results/token_compute.csv).
