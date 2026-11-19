"""model.type -> policies/<type>.py 里的 Policy。加新模型 = 加一个文件。"""
from importlib import import_module


def build_policy(model_cfg, rtc):
    return import_module(f"policies.{model_cfg['type']}").Policy(model_cfg, rtc)
