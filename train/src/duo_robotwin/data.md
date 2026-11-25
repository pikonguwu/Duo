# RoboTwin 2.0 frame cache

Use the clean ALOHA AgileX training demonstrations from RoboTwin 2.0 (upstream project `RoboTwin-Platform/RoboTwin`). The experiment uses the first 50 clean demonstrations for each of 50 canonical tasks, with 549,787 total cached frames. The original cache uses the following layout.

```text
cache_meta.json
episodes.json
norm_stats.json
frames.npz
cam_high.{bin,idx.npy}
cam_left_wrist.{bin,idx.npy}
cam_right_wrist.{bin,idx.npy}
```

`frames.npz` supplies `state`, `action`, `episode_index`, and `frame_index`. State and action use the order `L1..L6,Lgripper,R1..R6,Rgripper`. Episode records in `episodes.json` specify the `episode_index`, a half-open frame range `[from,to)`, and a fixed instruction in `task`. The index is `550*task_index + episode_number`, with both inputs zero-based. Each camera index stores half-open byte offsets into its JPEG file. Normalization uses the original per-coordinate 1st and 99th percentiles. Training ignores padded entries after the last action in an episode.

Use the original cache when reproducing a recorded training run. To pack already aligned trajectories, prepare one NPZ per episode containing `state` and `action` of shape `(T,14)` plus the three camera arrays of shape `(T,224,224,3)` in uint8 RGB. Supply the canonical task IDs and selected training instructions explicitly in a JSONL inventory. For example, the first line can be

```json
{"task_index":0,"episode":0,"instruction":"Adjust the bottle.","npz":"episodes/task00_ep00.npz"}
```

Paths are relative to the inventory. The packing command preserves the supplied alignment and computes quantiles and JPEG indices locally.

```bash
python -m duo_robotwin.prepare_cache --manifest /path/to/episodes.jsonl --out data/robotwin-clean2500
```

The packer does not guess action offsets from raw HDF5 trajectories or reconstruct the original instruction choices. Source export, camera resizing, and instruction selection must be provided for an independently generated cache. JPEG re-encoding can change pixel values.
