"""Local or torchrun training for the RoboTwin FLOWER and Duo variants."""
import argparse
from contextlib import nullcontext
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from .config import clean_episode_ids, default_path, load_config
from .dataset import RoboTwinDataset
from .memory import enable_activation_checkpointing
from .policies import make_policy, routing_contract
from .training_stream import Stream

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
SEED, WARMUP, CHUNK = 42, 500, 50


def lr_scale(step, horizon):
    phase = math.pi * min(step, horizon) / horizon
    return min(1.0, step / WARMUP) * (0.1 + 0.45 * (1.0 + math.cos(phase)))


def probe_indices(dataset, config=None):
    config = config or load_config()
    expected = clean_episode_ids(config)
    per_task = config["clean_training"]["episodes_per_task"]
    if dataset.ep_list != expected:
        raise ValueError("The cache episode IDs differ from the RoboTwin clean training split.")
    return [
        int(np.searchsorted(dataset.frames, (row["from"] + row["to"]) // 2))
        for row in (dataset.episodes[eid] for eid in expected[per_task - 1::per_task])
    ]


def files_identity(root, files):
    hashes = {}
    for path in sorted(files):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[path.relative_to(root).as_posix()] = digest.hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def cache_identity(root):
    names = ("cache_meta.json", "episodes.json", "norm_stats.json", "frames.npz",
             *(f"{camera}.idx.npy" for camera in CAMERAS), *(f"{camera}.bin" for camera in CAMERAS))
    return files_identity(root, (root / name for name in names))


def run_inputs(cache, florence):
    code_root = Path(__file__).resolve().parents[1]
    code = [*(code_root / "duo_robotwin").glob("*.py"), *(code_root / "flower").rglob("*.py")]
    assets = (path for path in florence.rglob("*")
              if path.is_file() and not any(p.startswith(".") for p in path.relative_to(florence).parts)
              and path.suffix in (".bin", ".safetensors", ".json", ".txt", ".py", ".model"))
    return {
        "cache": cache_identity(cache),
        "code": files_identity(code_root, code),
        "florence": files_identity(florence, assets),
        "pytorch": str(torch.__version__),
    }


def checkpoint(path, payload):
    tmp = path.with_suffix(".pt.tmp")
    with tmp.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def gather(value, world):
    if world == 1:
        return [value]
    values = [None] * world
    dist.all_gather_object(values, value)
    return values


def capture_rng(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def device_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


@torch.no_grad()
def probe_loss(model, loader, device):
    modes = [(module, module.training) for module in model.modules()]
    cuda_devices = [device.index] if device.type == "cuda" else []
    model.eval()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(12345)
            weighted, count = 0.0, 0
            for host_batch in loader:
                batch = device_batch(host_batch, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = model(batch)
                n = len(batch["actions"])
                weighted += float(loss) * n
                count += n
        return weighted / count
    finally:
        for module, training in modes:
            module.training = training


def train(args, recipe, benchmark=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    if recipe["batch"] % (world * args.microbatch):
        raise ValueError("The global batch must divide by world size × microbatch.")
    accumulation = recipe["batch"] // (world * args.microbatch)
    if args.stop_after is not None and not 1 <= args.stop_after <= recipe["updates"]:
        raise ValueError("--stop-after must lie within the recipe's update budget.")
    stop = args.stop_after or recipe["updates"]

    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    dataset = RoboTwinDataset(args.cache, chunk=CHUNK)
    anchors = probe_indices(dataset, benchmark)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=0,
                                 shuffle=True, drop_last=True)
    data_loader = DataLoader(dataset, batch_size=args.microbatch, sampler=sampler, drop_last=True,
                             num_workers=args.workers, persistent_workers=args.workers > 0,
                             pin_memory=device.type == "cuda",
                             generator=torch.Generator().manual_seed(SEED + rank))
    if len(data_loader) == 0:
        raise ValueError("The dataset has no full per-rank microbatch.")
    anchors_loader = DataLoader(Subset(dataset, anchors), batch_size=len(anchors), shuffle=False,
                                generator=torch.Generator().manual_seed(12345))
    stream = Stream(data_loader, sampler)
    input_signatures = [run_inputs(args.cache, args.florence) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(input_signatures, src=0)
    config = dict(variant=args.variant, recipe=recipe, seed=SEED, action_chunk=CHUNK,
                  world_size=world, microbatch=args.microbatch, accumulation=accumulation,
                  device=args.device, activation_checkpointing=args.activation_checkpointing,
                  routing=routing_contract(args.variant), inputs=input_signatures[0],
                  florence=str(args.florence.resolve()))
    normalization = {"state": dataset.norm_state.to_dict(), "action": dataset.norm_action.to_dict()}
    out = args.out.resolve()
    lock = None
    try:
        if rank == 0:
            out.mkdir(parents=True, exist_ok=True)
            lock = (out / ".train.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            contents = set(p.name for p in out.iterdir()) - {".train.lock"}
            if not args.resume and contents:
                raise FileExistsError(f"Use a new run directory: {out}")
            if not args.resume:
                (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if world > 1:
            dist.barrier()
        raw = make_policy(args.variant, str(args.florence), None if args.resume else str(args.pretrained_head))
        raw.to(device).train()
        if args.activation_checkpointing:
            enable_activation_checkpointing(raw)
        vlm, head = [], []
        for name, param in raw.named_parameters():
            if param.requires_grad:
                (vlm if name.startswith("vlm.") else head).append(param)
        optimizer = torch.optim.AdamW([{"params": vlm, "lr": recipe["vlm_lr"]},
                                       {"params": head, "lr": recipe["head_lr"]}],
                                      weight_decay=0.01)
        model = (DistributedDataParallel(raw, device_ids=[local_rank] if device.type == "cuda" else None,
                                         find_unused_parameters=True)
                 if world > 1 else raw)
        start, best = 0, float("inf")
        if args.resume:
            # Resume only full checkpoints produced by this entry point.
            payload = torch.load(out / "latest.pt", map_location="cpu", weights_only=False)
            if (payload.get("format") != "duo-robotwin-training-v1" or
                    payload["config"] != config or payload["norm"] != normalization):
                raise ValueError("Resume checkpoint differs in recipe, data, routing, or batch plan.")
            raw.load_state_dict(payload["model"], strict=True)
            optimizer.load_state_dict(payload["optimizer"])
            start, best = payload["step"], payload["best"]
            states = payload["ranks"]
            if len(states) != world or not 0 < start < stop:
                raise ValueError("Resume requires all ranks and a checkpoint before the target update.")
            stream.load_state_dict(states[rank]["cursor"])
            if stream.seen != start * accumulation:
                raise ValueError("Checkpoint cursor and update count disagree.")
            restore_rng(states[rank]["rng"], device)
            del payload
        else:
            stream.set_epoch(0)
            if rank == 0:
                print("Initialization:", getattr(raw, "pretrain_report", None), flush=True)

        optimizer.zero_grad(set_to_none=True)
        for step in range(start + 1, stop + 1):
            loss_sum = 0.0
            for micro in range(accumulation):
                batch = device_batch(next(stream), device)
                sync = model.no_sync() if world > 1 and micro + 1 < accumulation else nullcontext()
                with sync:
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        loss = model(batch)
                    finite = torch.isfinite(loss.detach()).to(torch.int32)
                    if world > 1:
                        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if not int(finite):
                        raise FloatingPointError(f"Nonfinite loss at update {step}, microbatch {micro}.")
                    (loss / accumulation).backward()
                loss_sum += float(loss.detach()) / accumulation
            norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0, error_if_nonfinite=True)
            scale = lr_scale(step, recipe["cosine_steps"])
            for group, base in zip(optimizer.param_groups, (recipe["vlm_lr"], recipe["head_lr"])):
                group["lr"] = base * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step == 1 or step % 50 == 0 or step == stop:
                record = {"step": step, "loss": sum(gather(loss_sum, world)) / world,
                          "grad_norm": float(norm), "epoch": stream.epoch,
                          "lr_head": recipe["head_lr"] * scale, "lr_vlm": recipe["vlm_lr"] * scale}
                if rank == 0:
                    with (out / "train.jsonl").open("a") as log:
                        log.write(json.dumps(record) + "\n")
                    print(record, flush=True)
            probe_due = step % recipe["probe_every"] == 0 or step == recipe["updates"]
            if probe_due or step == stop:
                if rank == 0:
                    score = probe_loss(raw, anchors_loader, device) if probe_due else None
                    if score is not None and not math.isfinite(score):
                        raise FloatingPointError(f"Nonfinite probe loss at update {step}.")
                else:
                    score = None
                scores = [score]
                if world > 1:
                    dist.broadcast_object_list(scores, src=0)
                score = scores[0]
                improved = score is not None and score < best * 0.998
                if improved:
                    best = score
                states = gather({"cursor": stream.state_dict(), "rng": capture_rng(device)}, world)
                if rank == 0:
                    inference = {"step": step, "config": config, "model": raw.state_dict(), "norm": normalization}
                    if improved:
                        checkpoint(out / "best_inference.pt", inference)
                    if step == recipe["updates"]:
                        checkpoint(out / "last_inference.pt", inference)
                    if score is not None:
                        with (out / "probe.jsonl").open("a") as log:
                            log.write(json.dumps({"step": step, "loss": score, "best": best}) + "\n")
                    checkpoint(out / "latest.pt", {**inference, "format": "duo-robotwin-training-v1",
                                                    "best": best, "optimizer": optimizer.state_dict(), "ranks": states})
                if world > 1:
                    dist.barrier()
    finally:
        if lock is not None:
            lock.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipes", type=Path, default=default_path())
    parser.add_argument("--variant", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--florence", type=Path, required=True)
    parser.add_argument("--pretrained-head", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--microbatch", type=int, required=True, help="Per rank.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--activation-checkpointing", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute update, retaining the original LR horizon.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = load_config(args.recipes)
    recipes = config.get("flower", config)  # Also accept a standalone FLOWER recipe map.
    if args.variant not in recipes:
        parser.error("unknown variant, choose: " + ", ".join(recipes))
    if args.microbatch < 1 or args.workers < 0:
        parser.error("microbatch must be positive and workers nonnegative")
    if not args.cache.is_dir() or not args.florence.is_dir():
        parser.error("--cache and --florence must be existing local directories")
    if not args.resume and (args.pretrained_head is None or not args.pretrained_head.is_file()):
        parser.error("--pretrained-head must point to a trusted local file on a fresh run")
    train(args, recipes[args.variant], config if "flower" in config else None)


if __name__ == "__main__":
    main()
