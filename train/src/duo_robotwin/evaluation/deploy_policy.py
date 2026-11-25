"""RoboTwin hooks for release-format FLOWER checkpoints."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def get_model(args):
    from duo_robotwin.policies import make_policy

    device = torch.device(args.get("device", "cuda"))
    ckpt = torch.load(Path(args["checkpoint"]), map_location="cpu", weights_only=False)
    policy = make_policy(ckpt["config"]["variant"], args["florence"],
                         gate=args.get("gate", "open"))
    policy.load_state_dict(ckpt["model"], strict=True)
    return {"policy": policy.to(device).eval(), "device": device,
            "norm": ckpt["norm"], "episode": 0}


def reset_model(model):
    torch.manual_seed(42 + model["episode"])
    model["episode"] += 1


def _image(raw):
    rgb = np.asarray(raw, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected an RGB camera image")
    resized = Image.fromarray(rgb).resize((224, 224), Image.Resampling.BILINEAR, reducing_gap=2.0)
    return torch.from_numpy(np.asarray(resized).copy()).permute(2, 0, 1).unsqueeze(0)


def eval(env, model, observation):
    device = model["device"]
    cameras = observation["observation"]
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 14-dimensional joint state")
    st = model["norm"]["state"]
    normalized = np.where(st["dead"], 0, 2 * (state - st["lo"]) / st["rng"] - 1)
    batch = {key: _image(cameras[cam]["rgb"]).to(device)
             for key, cam in [("rgb_static", "head_camera"), ("rgb_gripper", "left_camera"),
                              ("rgb_third", "right_camera")]}
    batch["proprio"] = torch.as_tensor(normalized.clip(-1, 1), device=device, dtype=torch.float32)[None]
    batch["lang_text"] = [env.get_instruction()]
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = model["policy"].predict(batch)[0].float().cpu().numpy()
    ac = model["norm"]["action"]
    actions = np.where(ac["dead"], ac["lo"], (pred + 1) * ac["rng"] / 2 + ac["lo"])
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    for action in actions.astype(np.float32):
        env.take_action(action)
        if env.eval_success or env.take_action_cnt >= env.step_lim:
            break
