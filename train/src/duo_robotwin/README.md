# RoboTwin 2.0

All commands run from the `train/` directory unless a simulator checkout is specified. Models are trained on the 2,500 clean demonstrations (50 per task across 50 tasks) using eight NVIDIA H20 GPUs, and the final checkpoint is evaluated. [Experiment configurations](../../configs/robotwin.json) · [Rollout](evaluation/README.md) · [Results](results/robotwin.csv)

| Policy | Clean | Randomized | Training and evaluation |
|---|---:|---:|---|
| FLOWER | 68.68% | 31.62% | [FLOWER and Duo variants](flower.md) |
| InterACT | 53.34% | 1.70% | [ACT-based reproduction](#interact) |
| SmolVLA | 41.18% | 3.44% | [SmolVLA and SmolVLA-Duo](lerobot.md#smolvla) |
| Lila-WAM | 58.92% | 6.90% | [Lila-WAM and Lila-WAM-Duo](lilawam/README.md) |
| $\pi_{0.5}$ | 70.70% | 46.00% | Official RoboTwin 2.0 leaderboard |
| FLOWER-Duo | 78.74% | 46.66% | [Physical-arm grouping](flower.md) |
| SmolVLA-Duo | 46.08% | 3.74% | [SmolVLA-Duo](lerobot.md#smolvla-duo) |
| Lila-WAM-Duo | 63.12% | 4.90% | [Lila-WAM-Duo](lilawam/README.md) |
| $\pi_{0.5}$-Duo | 80.36% | 54.38% | [$\pi_{0.5}$-Duo](lerobot.md#pi05-duo) |

Each Duo variant uses the same training configuration as its corresponding base policy, differing only in the use of the Duo action head. Externally reported baselines ($\pi_{0.5}$, StarVLA, Fast-WAM) are taken from the official RoboTwin 2.0 leaderboard, and TwinVLA from the original paper.

## InterACT

We reproduce InterACT with an ACT-based policy that initializes the visual backbone from pretrained ResNet-18 weights and trains arm-specific action decoders from random initialization (global batch 256, 40,000 updates, peak LR $10^{-4}$ / $10^{-5}$, cosine decay to 0%, warmup 1,000, weight decay $10^{-4}$, BF16 AMP, action chunk 50, seed 42).

Install the [FLOWER environment](../../README.md#quick-start), prepare the [clean2500 cache](data.md), and supply ImageNet ResNet-18 weights:

```bash
export DUO="$PWD"
torchrun --standalone --nproc-per-node=2 -m duo_robotwin.interact.train \
  --cache "$CACHE" --resnet "$RESNET18" --out runs/interact
mkdir -p "$DUO/runs/configs"
python -m duo_robotwin.config rollout.interact > "$DUO/runs/configs/interact.yml"
cd "$ROBOTWIN_ROOT"
PYTHONPATH="$DUO:$DUO/src${PYTHONPATH:+:$PYTHONPATH}" python script/eval_policy.py \
  --config "$DUO/runs/configs/interact.yml" --overrides \
  --task_name open_laptop --task_config demo_clean --checkpoint "$INTERACT_CHECKPOINT"
```

Use `demo_randomized` for the randomized evaluation setting.
