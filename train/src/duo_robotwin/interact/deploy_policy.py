"""RoboTwin hooks for the task-conditioned InterACT checkpoint."""

import torch

from duo_robotwin.config import recipe
from duo_robotwin.evaluation.deploy_policy import eval, reset_model
from .model import InterACT

CAMERAS = ("rgb_static", "rgb_gripper", "rgb_third")


class RoboTwinInterACT(InterACT):
    def predict(self, batch):
        images = [batch[key] for key in CAMERAS]
        actions, _, _ = self(images, batch["proprio"], self.task_id)
        return actions.float().clamp(-1, 1)


def get_model(args):
    device = torch.device(args.get("device", "cuda"))
    ckpt = torch.load(args["checkpoint"], map_location="cpu", weights_only=False)
    tasks = ckpt.get("tasks") or recipe("protocol")["tasks"]
    policy = RoboTwinInterACT(n_tasks=len(tasks))
    policy.load_state_dict(ckpt["model"], strict=True)
    policy.register_buffer("task_id", torch.tensor([tasks.index(args["task_name"])]), persistent=False)
    return {"policy": policy.to(device).eval(), "device": device, "norm": ckpt["norm"], "episode": 0}
