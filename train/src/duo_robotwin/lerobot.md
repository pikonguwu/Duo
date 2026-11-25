# LeRobot Policies on RoboTwin 2.0

Use Python 3.12 in a separate environment from FLOWER:

```bash
python3.12 -m venv .venv-transfer
source .venv-transfer/bin/activate
python -m pip install 'lerobot[training,smolvla,pi] @ git+https://github.com/huggingface/lerobot.git@e40b58a8dfa9e7b86918c374791599d070518d11' 'transformers==5.5.4' 'accelerate==1.14.0'
export PYTHONPATH="$PWD/src:$PWD/src/duo_robotwin/smolvla:$PWD/src/duo_robotwin/pi05${PYTHONPATH:+:$PYTHONPATH}"
```

Run from `train/`. Supply the 2,500 clean RoboTwin demonstrations under `data/robotwin`.

## SmolVLA

Fine-tune the released SmolVLA base policy (`assets/smolvla`, `assets/smolvlm`) with global batch 32 (4 per rank on 8 GPUs), 100,000 updates, AdamW, peak LR $10^{-4}$ (action head and VLM), cosine schedule decaying to 2.5% with 1,000 warmup updates, weight decay $10^{-10}$, gradient clipping 10, BF16, action chunk 50, and seed 1,000:

```bash
torchrun --standalone --nproc-per-node=8 src/duo_robotwin/smolvla/train_baseline.py
```

## SmolVLA-Duo

Uses the identical configuration as SmolVLA with the Duo action head:

```bash
torchrun --standalone --nproc-per-node=8 src/duo_robotwin/smolvla/train.py
```

## $\pi_{0.5}$-Duo

Supply the base policy under `assets/pi05` and local PaliGemma tokenizer. Train with global batch 8 (4 per rank on 2 GPUs), 45,000 updates, AdamW, peak LR $2.5\times 10^{-5}$, cosine schedule decaying to 10% with 1,000 warmup updates, weight decay 0.01, gradient clipping 1.0, BF16 AMP, action chunk 50, and seed 42:

```bash
export COMPARISON_VARIANT=duo DUO_TRAIN_GATE=1
export DUO_TOKENIZER="$PWD/assets/paligemma-tokenizer"
torchrun --standalone --nproc-per-node=2 src/duo_robotwin/pi05/train.py --output_dir=runs/pi05-duo
```

## Verification and rollout

```bash
HF_HUB_OFFLINE=1 python -m unittest discover -s src/duo_robotwin/smolvla/tests -p 'test_*.py'
HF_HUB_OFFLINE=1 python src/duo_robotwin/pi05/test_policy.py
```

See [evaluation/README.md](evaluation/README.md) for RoboTwin rollout instructions, and [lilawam/README.md](lilawam/README.md) for Lila-WAM / Lila-WAM-Duo.
