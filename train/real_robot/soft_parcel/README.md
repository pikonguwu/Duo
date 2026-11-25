# Soft-parcel Training on AgileX Piper X

The dataset loaders read 30 Hz RGB observations (head, left wrist, right wrist) and 14-D bimanual joint states (left arm + gripper, right arm + gripper), predicting 50-step absolute joint-action chunks while preserving episode boundaries and masking padded steps.

## FLOWER-Duo

Using the FLOWER environment from the [main README](../../README.md), initialize Florence-2-large and the pretrained FLOWER action head and train with global batch 512, 8,000 updates, peak LR $4\times 10^{-4}$ (head) / $4\times 10^{-5}$ (VLM), warmup 1,000, weight decay 0.05, cosine decay to 10%, and early stopping after 50 consecutive updates without training-loss improvement:

```bash
torchrun --standalone --nproc-per-node=8 -m real_robot.soft_parcel.train_flower \
  --config real_robot/soft_parcel/flower_train.json \
  --out runs/soft-parcel-flower
```

## $\pi_{0.5}$

Using the [LeRobot environment](../../src/duo_robotwin/lerobot.md), train with global batch 512 (64 per rank on 8 GPUs), 8,185 updates, peak LR $2.5\times 10^{-5}$, warmup 1,000, weight decay 0.01, and cosine decay to 10%:

```bash
export DUO_TOKENIZER="$PWD/assets/paligemma-tokenizer"
torchrun --standalone --nproc-per-node=8 -m real_robot.soft_parcel.train_pi05 \
  --config_path=real_robot/soft_parcel/pi05_train.json
```
