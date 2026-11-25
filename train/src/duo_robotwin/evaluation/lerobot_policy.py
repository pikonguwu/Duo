"""RoboTwin policy hooks for the SmolVLA and π₀.₅ checkpoints, including their Duo variants."""
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors


def get_model(args):
    checkpoint = Path(args["checkpoint"])
    device = args.get("device", "cuda")
    tokenizer = args["tokenizer"]
    family = args["family"]
    if family == "smolvla":
        from lerobot_policy_smolvla_duo import SmolVLADuoConfig  # register checkpoint type
    cfg = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    cfg.device = device
    if family == "smolvla" and cfg.type in ("smolvla", "smolvla_duo"):
        if cfg.num_steps != 10 or cfg.chunk_size != 50:
            raise ValueError("Expected a 50-action SmolVLA chunk and 10 flow steps")
        cfg.vlm_model_name = tokenizer
        if cfg.type == "smolvla":
            from lerobot.policies.smolvla import SmolVLAPolicy
            policy = SmolVLAPolicy.from_pretrained(checkpoint, config=cfg, strict=True)
        else:
            from lerobot_policy_smolvla_duo.modeling_smolvla_duo import SmolVLADuoPolicy
            if cfg.duo_gate_mode != "open":
                raise ValueError("Expected the open SmolVLA-Duo gate")
            policy = SmolVLADuoPolicy.from_pretrained(checkpoint, config=cfg)
    elif family in ("pi05", "pi05_baseline") and cfg.type == "pi05":
        from comparison import ensure_duo_step
        from strict_policy import load_policy
        variant = "baseline" if family == "pi05_baseline" else "duo"
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        policy = load_policy(checkpoint, cfg, variant=variant)
    else:
        raise ValueError(f"Wrong family or checkpoint configuration: {family}, {cfg.type}")
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device},
                                "tokenizer_processor": {"tokenizer_name": tokenizer}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}})
    if family == "pi05":
        ensure_duo_step(pre, "duo", training=False).override_gate = 1.0
    return {"policy": policy.to(device).eval(), "pre": pre, "post": post,
            "device": torch.device(device), "episode": 0}


def reset_model(model):
    model["policy"].reset()
    torch.manual_seed(42 + model["episode"])
    model["episode"] += 1


def eval(env, model, observation):
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected a finite 14-dimensional joint state")
    batch = {"observation.state": torch.from_numpy(state)[None], "task": [env.get_instruction()]}
    for name, camera in [("cam_high", "head_camera"), ("cam_left_wrist", "left_camera"),
                         ("cam_right_wrist", "right_camera")]:
        rgb = np.asarray(observation["observation"][camera]["rgb"], dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError("Expected an RGB camera image")
        batch["observation.images." + name] = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().div_(255)
    device = model["device"]
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        pred = model["policy"].predict_action_chunk(model["pre"](batch))
        actions = model["post"](pred)[0].float().cpu().numpy()
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    for action in actions:
        env.take_action(action)
        if env.eval_success or env.take_action_cnt >= env.step_lim:
            break
