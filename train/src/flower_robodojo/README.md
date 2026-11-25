# FLOWER and FLOWER-Duo on RoboDojo

## Training prerequisites

Run from `train/` after installing the [package](../../README.md) with PyTorch 2.7.1 and torchvision 0.22.1 for your CUDA environment. Supply a local `microsoft/Florence-2-large` snapshot and the released FLOWER pretrained action-head weights (`360000_model_weights.pt`).

## Training

Use the official `RoboDojo-Benchmark/RoboDojo` dataset (3,500 demonstrations recorded at 25 Hz in LeRobot v2.1 format). Both FLOWER and FLOWER-Duo share the same schedule: global batch 512, 20,000 updates, AdamW, peak LR $10^{-4}$ (action head) / $2\times 10^{-5}$ (VLM backbone), cosine decay to 0% with 500 warmup updates, weight decay 0.01, gradient clipping 1.0, BF16 AMP, action chunk 50, and seed 42. The final checkpoint (`checkpoints/final.pt`) is evaluated for both.

```bash
python -m flower_robodojo.data \
  --root /path/to/robodojo-lerobot-v21 \
  --output data/robodojo

torchrun --standalone --nproc-per-node=8 -m flower_robodojo.train \
  --config configs/robodojo/duo.json \
  --manifest data/robodojo/manifest.json \
  --florence /path/to/Florence-2-large \
  --pretrained-head /path/to/360000_model_weights.pt \
  --microbatch 32 --out runs/robodojo-duo
```

For the FLOWER baseline, use `--config configs/robodojo/baseline.json` and a separate output directory. Each evaluation call predicts 50 actions and executes the first 16 before replanning.

See [evaluation/README.md](evaluation/README.md) for rollout instructions and [results/robodojo.csv](results/robodojo.csv) for recorded scores (FLOWER: 4.89 score / 1.63% SR; FLOWER-Duo: 7.07 score / 3.75% SR; TwinVLA: 0.70 score / 0.27% SR).
