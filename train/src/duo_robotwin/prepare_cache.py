"""Pack explicit, aligned RoboTwin clean trajectories into the FLOWER RGB cache."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .config import load_config

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SIZE = 224


def pack(manifest, output, *, tasks=None, per_task=None):
    config = load_config()
    clean = config["clean_training"]
    tasks = len(config["protocol"]["tasks"]) if tasks is None else tasks
    per_task = clean["episodes_per_task"] if per_task is None else per_task
    manifest = Path(manifest).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: (row["task_index"], row["episode"]))
    expected = [(task, episode) for task in range(tasks) for episode in range(per_task)]
    if [(row["task_index"], row["episode"]) for row in rows] != expected:
        raise ValueError("Supply an unambiguous clean episode inventory for every requested task.")
    output.parent.mkdir(parents=True, exist_ok=True)
    state, action, episode_index, frame_index, episodes = [], [], [], [], []
    offsets = {camera: [] for camera in CAMERAS}
    offset = 0
    with tempfile.TemporaryDirectory(prefix=".frame-cache-", dir=output.parent) as temp:
        stage = Path(temp) / "cache"
        stage.mkdir()
        with ExitStack() as stack:
            bins = {camera: stack.enter_context((stage / f"{camera}.bin").open("wb"))
                    for camera in CAMERAS}
            for row in rows:
                eid = clean["episode_stride"] * row["task_index"] + row["episode"]
                instruction = row["instruction"].strip()
                if not instruction:
                    raise ValueError(f"Episode {eid} needs a nonempty instruction.")
                with np.load(manifest.parent / row["npz"], allow_pickle=False) as src:
                    obs = np.asarray(src["state"], dtype=np.float32)
                    acts = np.asarray(src["action"], dtype=np.float32)
                    n = len(obs)
                    if (n < 1 or obs.shape != (n, 14) or acts.shape != (n, 14)
                            or not np.isfinite(obs).all() or not np.isfinite(acts).all()):
                        raise ValueError(f"Episode {eid} needs finite aligned 14-D state and action rows.")
                    for camera in CAMERAS:
                        images = src[camera]
                        if images.shape != (n, SIZE, SIZE, 3) or images.dtype != np.uint8:
                            raise ValueError(f"Episode {eid}, {camera}: expected (T,224,224,3) uint8 RGB.")
                        handle = bins[camera]
                        for image in images:
                            start = handle.tell()
                            ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                                                    [cv2.IMWRITE_JPEG_QUALITY, 95])
                            if not ok:
                                raise ValueError(f"JPEG encoding failed for {eid}, {camera}.")
                            handle.write(jpeg.tobytes())
                            offsets[camera].append((start, handle.tell()))
                state.append(obs)
                action.append(acts)
                episode_index.append(np.full(n, eid, dtype=np.int64))
                frame_index.append(np.arange(n, dtype=np.int64))
                episodes.append({"episode_index": eid, "from": offset, "to": offset + n, "task": instruction})
                offset += n

        numerical = {"state": np.concatenate(state), "action": np.concatenate(action)}
        np.savez(stage / "frames.npz", **numerical, episode_index=np.concatenate(episode_index),
                 frame_index=np.concatenate(frame_index))
        for camera in CAMERAS:
            np.save(stage / f"{camera}.idx.npy", np.asarray(offsets[camera], dtype=np.int64))
        stats = {key: {"min": values.min(0).tolist(), "max": values.max(0).tolist(),
                       **dict(zip(("q01", "q99"), np.quantile(values, [0.01, 0.99], axis=0).tolist()))}
                 for key, values in numerical.items()}
        for name, data in {
            "cache_meta.json": {"size": SIZE, "cams": CAMERAS, "frames": offset, "episodes": len(rows)},
            "episodes.json": episodes,
            "norm_stats.json": stats,
        }.items():
            (stage / name).write_text(json.dumps(data, indent=2) + "\n")
        stage.rename(output)
    return {"episodes": len(rows), "frames": offset, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(pack(args.manifest, args.out), indent=2))


if __name__ == "__main__":
    main()
