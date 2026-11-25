# Real-world Inference (AgileX Piper X)

Unified 30 Hz real-robot inference code for evaluating **FLOWER-Duo** and **$\pi_{0.5}$** on the AgileX Piper X dual-arm robot across the three real-world tasks reported in the paper:

- **Soft-parcel handling**: [`configs/soft_parcel_flower_duo.yaml`](configs/soft_parcel_flower_duo.yaml), [`configs/soft_parcel_pi05.yaml`](configs/soft_parcel_pi05.yaml)
- **Rigid-parcel handling**: [`configs/rigid_parcel_flower_duo.yaml`](configs/rigid_parcel_flower_duo.yaml), [`configs/rigid_parcel_pi05.yaml`](configs/rigid_parcel_pi05.yaml)
- **Box packing**: [`configs/box_packing_flower_duo.yaml`](configs/box_packing_flower_duo.yaml), [`configs/box_packing_pi05.yaml`](configs/box_packing_pi05.yaml)

## Directory layout

```text
infer/
├── run.sh                      # Entry script: ./run.sh configs/<config>.yaml [--mode offline|dry|engage]
├── infer.py                    # Main runner (offline self-test / dry read-only / engage execution)
├── worker.py                   # Optional subprocess policy worker for isolated Python environments
├── recorder.py                 # Background head-camera MP4 recorder during engage runs
├── policies/
│   ├── base.py                 # Shared unit conversion, seeding, RTC guidance, smoothing, and safety checks
│   ├── flower.py               # FLOWER-Duo inference policy (Florence-2-large + 12-layer action Transformer)
│   └── pi05.py                 # pi0.5 inference policy
├── configs/                    # Task- and policy-specific inference YAML configurations
├── rigs/                       # Robot arm and camera rig configurations
├── poses/                      # Initial reset poses (soft.json, box.json, zero.json)
├── assets/paligemma_tokenizer/ # Offline PaliGemma tokenizer for pi0.5
└── third_party/flower/         # FLOWER-Duo model implementation and Florence-2-large config
```

## Usage

Update the placeholder paths (`python`, `model.checkpoint`, and `dit_mit` in `rigs/*.yaml`) to match your local robot environment, then run:

```bash
# 1. Offline self-test (no hardware required)
./run.sh configs/soft_parcel_flower_duo.yaml

# 2. Read-only dry run with live cameras and joint states
./run.sh configs/soft_parcel_flower_duo.yaml --mode dry --duration 15

# 3. Live real-robot rollout
./run.sh configs/soft_parcel_flower_duo.yaml --mode engage
```
