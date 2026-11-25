# Duo — Training Code

Training and evaluation code for *Duo: Towards Spatiotemporal Action Coordination in Bimanual Policies*.

| Benchmark | Experiments |
|---|---|
| RoboTwin 2.0 | [Baseline and Duo policies](src/duo_robotwin/README.md) · [Training configurations](configs/robotwin.json) · [FLOWER and ablations](src/duo_robotwin/flower.md) |
| RoboDojo | [FLOWER and FLOWER-Duo training](src/flower_robodojo/README.md) · [Evaluation](src/flower_robodojo/evaluation/README.md) · [Results](src/flower_robodojo/results/robodojo.csv) |
| Real-world experiments | [Soft-parcel, rigid-parcel, and box-packing configs](real_robot/README.md) |

## Quick start

From the `train/` directory on Linux (Python 3.10–3.12):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1
python -m pip install -e '.[test]'
HF_HUB_OFFLINE=1 python -m pytest -q
```
