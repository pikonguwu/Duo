"""FLOWER（Florence-2-large + 12 层 DiT）。checkpoint = 训练导出的 .pt（EMA）。

支持 sp0（deg_mm）与 bp2（units: rad_ratio_contiguous）。
归一化、采样步数从 checkpoint 自带 config 读取；旧格式 model 是 list 时用 ema_keys.json 补键名。
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .base import BasePolicy, check_frame, resolve_path

VENDOR = Path(__file__).resolve().parent.parent / 'third_party' / 'flower'
sys.path.insert(0, str(VENDOR))
from flower_native import FlowerNative  # noqa: E402
from original_data import Normalizer  # noqa: E402

CAMERA_KEYS = {'rgb_static': 'head_cam', 'rgb_gripper': 'left_cam', 'rgb_third': 'right_cam'}


class _Flower(FlowerNative):
    def __init__(self, florence_dir, images, image_norm='checkpoint'):
        super().__init__(str(florence_dir), pretrained_head=None)
        token = self.tokenizer.convert_tokens_to_ids('<Flow>')
        prompt = self.vlm.get_input_embeddings().weight[token].detach().clone().view(1, 1, -1)
        del self.prompt_embeds
        self.register_buffer('prompt_embeds', prompt)
        if image_norm == 'checkpoint' and images:
            self.img_mean.copy_(torch.tensor(images['mean']).view(1, 3, 1, 1))
            self.img_std.copy_(torch.tensor(images['std']).view(1, 3, 1, 1))


class Policy(BasePolicy):
    def __init__(self, m, rtc):
        super().__init__(m, rtc)
        self.device = torch.device(m.get('device', os.environ.get('FLOWER_DEVICE', 'cuda')))
        torch.set_num_threads(4)
        c = torch.load(self.path, map_location='cpu', weights_only=True, mmap=True)
        conf = c['config']
        self.step, self.horizon = int(c['step']), int(conf['chunk_size'])
        self.sample_steps = int(m.get('sample_steps', conf['model']['num_sampling_steps']))
        self.image_size = tuple(conf['images']['size'])
        self.norm_state, self.norm_action = Normalizer(c['norm']['observation.state']), Normalizer(c['norm']['action'])
        weights = c['model']
        if not isinstance(weights, dict):
            keys = json.loads((VENDOR / 'ema_keys.json').read_text())
            assert len(keys) == len(weights), 'ema_keys.json does not match this checkpoint'
            weights = dict(zip(keys, weights))
        florence = resolve_path(m['florence']) if m.get('florence') else (VENDOR / 'Florence-2-large')
        self.model = _Flower(florence, conf.get('images'), m.get('image_norm', 'checkpoint'))
        self.model.load_state_dict(weights, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.mode += f' (step {self.step}, {c.get("weights", "?")}, {self.sample_steps} Euler steps)'

    def reset(self):
        self.model.reset()

    def infer(self, frames, model_state):
        batch = {'proprio': torch.from_numpy(self.norm_state(model_state))[None].to(self.device), 'lang_text': [self.task]}
        for key, cam in CAMERA_KEYS.items():
            im = Image.fromarray(check_frame(frames, cam)).resize(self.image_size, Image.Resampling.BILINEAR, reducing_gap=2.0)
            batch[key] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            normalized = self.model.predict(batch, steps=self.sample_steps)[0].float().cpu().numpy()
        return self.norm_action.inverse(normalized)

    def guide(self, model_prefix, delay):
        p = torch.as_tensor(self.norm_action(model_prefix), dtype=torch.float32)
        return self.rtc_patch(self.model, 'dit_forward', p, delay, x=(0, 'z'), t=(1, 't'))
