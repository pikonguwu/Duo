# RoboTwin 2.0 rollout

Install the official simulator at revision `bf44be51cf5717a5595ce59447f2cf5263d2aa95`, its assets and the chosen policy's dependencies. From the simulator directory use the [official driver](https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/script/eval_policy.py). Set `DUO` to the absolute path of this release. The example YAML names one task and uses paths that you should replace with your local checkpoints.

```bash
export PYTHONPATH="$DUO/src:$DUO/src/duo_robotwin/pi05:$DUO/src/duo_robotwin/smolvla${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$DUO/runs/configs"
python -m duo_robotwin.config rollout.flower > "$DUO/runs/configs/flower.yml"
python script/eval_policy.py --config "$DUO/runs/configs/flower.yml" \
  --overrides --task_name adjust_bottle --task_config demo_clean --instruction_type seen \
  --checkpoint /path/to/robotwin-duo/last_inference.pt --florence /path/to/Florence-2-large
```

The [protocol](../../../configs/robotwin.json) lists all 50 tasks. Each setting uses 100 expert-valid scenes per task, seed 0 and the original task step limit. The recorded SmolVLA protocol uses seen instructions on clean and unseen instructions on randomized scenes. For FLOWER-Duo, compare `--gate open` with `--gate closed` on the same physical-arm checkpoint. The evaluator consumes 50 actions per observation or stops earlier at the episode boundary.

For SmolVLA or π₀.₅, use `--policy_name duo_robotwin.evaluation.lerobot_policy`, add `--family smolvla` or `--family pi05`, set `--checkpoint` to the native trained `pretrained_model` directory and set `--tokenizer` to the corresponding tokenizer snapshot. Run the driver with the LeRobot dependencies installed.

Native SmolVLA uses the same `--family smolvla` entry with its own baseline checkpoint. For the native π₀.₅ baseline, select `--family pi05_baseline`. See the [InterACT rollout command](../README.md#interact).

LiLa-WAM uses its own [RoboTwin evaluation bridge](../lilawam/README.md#rollout). It reads the head camera and end-effector poses, predicts a 32-step chunk and executes its first 16 actions.
