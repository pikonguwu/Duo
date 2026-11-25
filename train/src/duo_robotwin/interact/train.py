"""Train the task-conditioned InterACT baseline on the clean RoboTwin frame cache."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from duo_robotwin.config import default_path, load_config
from duo_robotwin.train import checkpoint, probe_indices
from duo_robotwin.dataset import RoboTwinDataset
from duo_robotwin.training_stream import Stream
from .deploy_policy import CAMERAS
from .model import CHUNK, InterACT, loss_fn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_path())
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--resnet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config.get("interact", config)
    if "interact" not in config:
        config = load_config()
    tasks = config["protocol"]["tasks"]
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(cfg["seed"] + rank)
        data = RoboTwinDataset(args.cache, chunk=CHUNK)
        anchors = probe_indices(data, config)
        probe = DataLoader(Subset(data, anchors), batch_size=len(anchors))
        sampler = DistributedSampler(data, world, rank, seed=cfg["seed"], drop_last=True)
        loader = DataLoader(data, batch_size=cfg["batch_per_rank"], sampler=sampler,
                            num_workers=args.workers, persistent_workers=args.workers > 0,
                            pin_memory=device.type == "cuda", drop_last=True,
                            prefetch_factor=4 if args.workers else None)
        if not len(loader):
            raise ValueError("The cache must contain a full batch on each rank")
        raw = InterACT(args.resnet, n_tasks=len(tasks)).to(device)
        groups = [
            {"params": [p for n, p in raw.named_parameters() if not n.startswith("backbone.")], "lr": cfg["lr"]},
            {"params": raw.backbone.parameters(), "lr": cfg["backbone_lr"]},
        ]
        optimizer = torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])
        model = DistributedDataParallel(raw, device_ids=[local] if device.type == "cuda" else None) if world > 1 else raw
        task_ids = torch.from_numpy(data.ep_of.astype("int64") // config["clean_training"]["episode_stride"])
        norm = {"state": data.norm_state.to_dict(), "action": data.norm_action.to_dict()}

        stream = Stream(loader, sampler)
        best = float("inf")
        for step in range(1, cfg["steps"] + 1):
            batch = next(stream)
            images = [batch[key].to(device) for key in CAMERAS]
            state, actions, mask = (batch[key].to(device) for key in ("proprio", "actions", "action_mask"))
            task = task_ids[batch["index"]].to(device)
            if step <= cfg["warmup"]:
                scale = step / cfg["warmup"]
            else:
                progress = (step - 1 - cfg["warmup"]) / (cfg["steps"] - cfg["warmup"])
                scale = 0.5 * (1 + math.cos(math.pi * progress))
            for group, lr in zip(optimizer.param_groups, (cfg["lr"], cfg["backbone_lr"])):
                group["lr"] = lr * scale
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred, mu, logvar = model(images, state, task, actions, mask)
            loss, l1, kl = loss_fn(pred.float(), actions, mask, mu.float(), logvar.float(), cfg["kl_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            optimizer.step()
            if rank == 0 and (step == 1 or step % 50 == 0):
                print(json.dumps({"step": step, "loss": loss.item(), "l1": l1.item(), "kl": kl.item()}), flush=True)
            if step % cfg.get("probe_every", 2000) == 0 or step == cfg["steps"]:
                if rank == 0:
                    raw.eval()
                    batch = next(iter(probe))
                    images = [batch[key].to(device) for key in CAMERAS]
                    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        pred, _, _ = raw(images, batch["proprio"].to(device), task_ids[batch["index"]].to(device))
                    mask = batch["action_mask"].to(device).unsqueeze(-1)
                    error = (pred.float() - batch["actions"].to(device)).abs()
                    score = ((error * mask).sum() / (mask.sum() * error.shape[-1])).item()
                    if not math.isfinite(score):
                        raise FloatingPointError(f"Nonfinite probe loss at step {step}")
                    state = {"step": step, "val_l1": score, "model": raw.state_dict(), "norm": norm, "config": cfg, "tasks": tasks}
                    checkpoint(args.out / "last.pt", state)
                    if score < best:
                        best = score
                        checkpoint(args.out / "best.pt", state)
                    print(json.dumps({"step": step, "val_l1": score, "best": best}), flush=True)
                    raw.train()
                if world > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
