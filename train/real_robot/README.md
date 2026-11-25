# Real-world Experiments (AgileX Piper X)

Training configurations for the three real-world tasks evaluated in the paper: **soft-parcel handling** (9.19 hours of demonstrations), **rigid-parcel handling** (10.02 hours), and **box packing** (4.71 hours), all teleoperated at 30 Hz.

All real-world policies predict 50-step action chunks at 30 Hz from three RGB cameras (head, left wrist, right wrist) and 14-D bimanual joint states, trained with AdamW, cosine LR decay to 10% of peak, gradient clipping at max norm 1.0, BF16 AMP, and random seed 42. On each task, training stops when the training loss shows no improvement for 50 consecutive optimizer updates.

| Task | Model | Global Batch | Updates | Peak LR (Head / VLM) | Warmup | Weight Decay | Config |
|---|---|---:|---:|---|---:|---:|---|
| Soft-parcel handling | FLOWER-Duo | 512 | 8,000 | $4\times 10^{-4}$ / $4\times 10^{-5}$ | 1,000 | 0.05 | [`soft_parcel/flower_train.json`](soft_parcel/flower_train.json) |
| Soft-parcel handling | $\pi_{0.5}$ | 512 | 8,185 | $2.5\times 10^{-5}$ / $2.5\times 10^{-5}$ | 1,000 | 0.01 | [`soft_parcel/pi05_train.json`](soft_parcel/pi05_train.json) |
| Rigid-parcel handling | FLOWER-Duo | 1,024 | 8,352 | $4\times 10^{-4}$ / $4\times 10^{-5}$ | 2,000 | 0.05 | [`rigid_parcel/flower_train.json`](rigid_parcel/flower_train.json) |
| Rigid-parcel handling | $\pi_{0.5}$ | 512 | 8,174 | $2.5\times 10^{-5}$ / $2.5\times 10^{-5}$ | 500 | 0.01 | [`rigid_parcel/pi05_train.json`](rigid_parcel/pi05_train.json) |
| Box packing | FLOWER-Duo | 640 | 19,000 | $10^{-4}$ / $10^{-5}$ | 100 | 0.05 | [`box_packing/flower_train.json`](box_packing/flower_train.json) |
| Box packing | $\pi_{0.5}$ | 256 | 10,000 | $5\times 10^{-5}$ / $5\times 10^{-5}$ | 500 | 0.01 | [`box_packing/pi05_train.json`](box_packing/pi05_train.json) |

See [`soft_parcel/README.md`](soft_parcel/README.md) for the data loader and launch commands.
