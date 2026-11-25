# LiLa-WAM and LiLa-WAM-Duo on RoboTwin

One 12-layer LiLa action transformer serves both arms. The action projections split 7+7 and the end-effector state splits 8+8. The head starts from the same random seed as the baseline. The pretrained DINOv3-L vision encoder stays frozen. Both variants retain LiLa's flow objective, task conditioning, and future-feature prediction.

## Setup

Set `DUO` to the absolute path of this release. The integration patch targets the commit below.

```bash
git clone https://github.com/teee000/LiLa-WAM.git
cd LiLa-WAM
git checkout 339860f65d5cde9e229c037b672889bc4f70497c
git apply "$DUO/src/duo_robotwin/lilawam/upstream.patch"
cp "$DUO/src/duo_robotwin/lilawam/models/vla_duovla.py" models/
cp "$DUO/src/duo_robotwin/lilawam/dataloader/frame_decode.py" dataloader/
cp "$DUO"/src/duo_robotwin/lilawam/{test_duovla,episode_ledger,eval_observation}.py .
cp "$DUO/src/duo_robotwin/lilawam/norm_stats.json" configs/
for variant in baseline duo; do
  python "$DUO/src/duo_robotwin/config.py" "lilawam.$variant" > "configs/$variant.yaml"
done
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

Use a separate environment with PyTorch, torchvision, Transformers with DINOv3 support, OmegaConf, SciPy, OpenCV, Pillow, h5py and tqdm. The rollout bridge also uses Matplotlib and the RoboTwin simulation environment. Test the training and inference wrappers on synthetic inputs with `python -m unittest -v test_duovla`.

## Train

Prepare 50 clean HDF5 demonstrations per task under `data/robotwin/<task>/demo_clean/data/`. This export has 2,500 episodes and 548,893 frames. Put the original DINOv3-L/16 snapshot under `weights/dinov3-vitl16`. Set the dataset, vision checkpoint and task-condition directories in both YAML files to absolute paths so training and simulator evaluation resolve the same assets.

```bash
python utils/precompute_task_cond.py --config configs/duo.yaml --output_dir "$PWD/features/task_cond"
torchrun --standalone --nproc-per-node=4 train.py \
  --config configs/duo.yaml --stop_after_epochs "$(python "$DUO/src/duo_robotwin/config.py" lilawam.stop_after_epochs)" \
  --norm_stats_path "$PWD/configs/norm_stats.json" --save_dir "$PWD/runs/duo"
```

For the baseline, use `configs/baseline.yaml` and a separate output directory. Both runs use a global batch of 1,024 (4 ranks × 64 samples × 4 accumulation steps) and a 40-epoch cosine schedule stopped at epoch 20. The reported Duo checkpoint is `checkpoint_epoch_20.pt`, at update 10,720.

## Rollout

Set `ROBOTWIN_ROOT` to the simulator checkout with its assets and `CHECKPOINT` to the absolute path of the trained checkpoint. Run this example from the patched LiLa-WAM directory in the simulation environment.

```bash
python eval_vla_bridge.py --task_names adjust_bottle \
  --task_config demo_clean --instruction_type unseen --seed 0 --test_num 100 \
  --ckpt_setting duo --checkpoint_ep 20 --checkpoint_path "$CHECKPOINT" \
  --model_base_path "$PWD" --vla_root "$PWD" \
  --config_path "$(dirname "$CHECKPOINT")/config.yaml" \
  --norm_stats_path "$PWD/configs/norm_stats.json" --save_root "$PWD/runs/eval-clean"
```

Use the [50-task list](../../../configs/robotwin.json) and a separate output directory for `demo_randomized`. Each observation produces a 32-step chunk using 10 flow steps. The controller executes the first 16 actions before observing again.
