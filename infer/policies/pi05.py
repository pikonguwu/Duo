"""pi0.5 统一适配器。自动识别两种权重目录：
1. 标准 LeRobot pretrained_model 目录（含 policy_preprocessor.json，如 sp0 ppu8、bp2 foldbox_water）
2. TXL pi05va 目录（含 pi05va_meta.json + tokenizer/，如 bp2 toy383 / toy549 / dagger124）
"""
import json
from contextlib import nullcontext

import numpy as np
import torch
from safetensors import safe_open

from dit_mit import STATE_KEYS
from dit_mit.preprocess import to_train_image
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

from .base import BasePolicy, check_frame, resolve_path

CAMERA_KEYS = {'head_cam': 'base_0_rgb', 'left_cam': 'left_wrist_0_rgb', 'right_cam': 'right_wrist_0_rgb'}
STATE_BINS = np.linspace(-1.0, 1.0, 257)[:-1]


class _MinMaxNorm:
    """pi05va_meta.json 里的 q01/q99 归一化。"""
    def __init__(self, d):
        self.clip = bool(d.get('clip', True))
        self.lo, self.rng, self.dead = np.asarray(d['lo'], np.float32), np.asarray(d['rng'], np.float32), np.asarray(d['dead'], bool)

    def __call__(self, x):
        y = np.where(self.dead, 0.0, 2.0 * (x - self.lo) / self.rng - 1.0)
        return (np.clip(y, -1.0, 1.0) if self.clip else y).astype(np.float32)

    def inverse(self, y):
        return np.where(self.dead, self.lo, (y + 1.0) * 0.5 * self.rng + self.lo).astype(np.float32)


def _strict_load(policy, safetensors_path):
    expected = policy.state_dict()
    with safe_open(str(safetensors_path), framework='pt', device='cpu') as f, torch.no_grad():
        if set(f.keys()) != set(expected):
            raise RuntimeError('checkpoint keys differ from PI05Policy')
        for key, target in expected.items():
            value = f.get_tensor(key)
            if value.shape != target.shape:
                raise RuntimeError(f'shape mismatch: {key}')
            target.copy_(value.to(target.dtype))


class Policy(BasePolicy):
    def __init__(self, m, rtc):
        meta_file = resolve_path(m['checkpoint']) / 'pi05va_meta.json'
        self.is_pi05va = meta_file.is_file()
        super().__init__(m, rtc, default_units='rad_ratio' if self.is_pi05va else 'deg_mm')

        cfg = PreTrainedConfig.from_pretrained(str(self.path), local_files_only=True)
        cfg.compile_model = False
        cfg.gradient_checkpointing = False
        cfg.rtc_config = None
        for k, v in (m.get('config_overrides') or {}).items():
            setattr(cfg, k, v)
        self.device = torch.device(m.get('device') or cfg.device)
        self.horizon = cfg.chunk_size

        if self.is_pi05va:
            from transformers import AutoTokenizer
            self.meta = json.loads(meta_file.read_text())
            self.task = m.get('task') or self.meta['task']
            self.ns, self.na = _MinMaxNorm(self.meta['norm']['state']), _MinMaxNorm(self.meta['norm']['action'])
            tok_dir = resolve_path(m['tokenizer']) if m.get('tokenizer') else (self.path / 'tokenizer')
            self.tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            cfg.device, cfg.dtype = 'cpu', m.get('dtype', 'float32')
            self.cfg = cfg
            self.policy = PI05Policy(cfg)
            _strict_load(self.policy, self.path / 'model.safetensors')
            self.policy.to(self.device).eval().requires_grad_(False)
            self.mode += f" (pi05va step {self.meta.get('step', '?')})"
        else:
            from lerobot.processor import (PolicyProcessorPipeline, batch_to_transition, policy_action_to_transition,
                                           transition_to_batch, transition_to_policy_action)
            assert not getattr(cfg, 'use_relative_actions', False), 'only absolute actions are supported'
            if hasattr(cfg, 'action_feature_names') and self.units.name == 'deg_mm':
                assert cfg.action_feature_names == STATE_KEYS, 'action order differs from the robot'
            self.jpeg_224 = bool(m.get('jpeg_224', False))
            self.robot_type = m.get('robot_type', 'bi_piperx_follower')
            dtype = m.get('dtype', 'bfloat16')
            cfg.device = 'cpu' if dtype == 'float32' else str(self.device)
            cfg.dtype = dtype
            self.use_autocast = (dtype == 'float32' and self.device.type == 'cuda')
            self.policy = PI05Policy(cfg)
            _strict_load(self.policy, self.path / 'model.safetensors')
            cfg.device = str(self.device)
            self.policy.to(self.device).eval().requires_grad_(False)
            tok_override = {'tokenizer_processor': {'tokenizer_name': str(resolve_path(m['tokenizer']))}} if m.get('tokenizer') else {}
            self.pre = PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=str(self.path), config_filename='policy_preprocessor.json',
                overrides={'device_processor': {'device': str(self.device)}, **tok_override},
                to_transition=batch_to_transition, to_output=transition_to_batch)
            self.post = PolicyProcessorPipeline.from_pretrained(
                pretrained_model_name_or_path=str(self.path), config_filename='policy_postprocessor.json',
                overrides={'device_processor': {'device': 'cpu' if self.use_autocast else str(self.device)}},
                to_transition=policy_action_to_transition, to_output=transition_to_policy_action)
            self.normalizer = next(s for s in self.pre.steps if hasattr(s, '_normalize_action'))

    def reset(self):
        self.policy.reset()
        if not self.is_pi05va:
            self.pre.reset(); self.post.reset()

    def infer(self, frames, model_state):
        if self.is_pi05va:
            images = [torch.from_numpy(to_train_image(check_frame(frames, c), 224, jpeg=True).astype(np.float32)
                                       .transpose(2, 0, 1) / 127.5 - 1.0).to(self.device)[None]
                      for c in ('head_cam', 'left_cam', 'right_cam')]
            masks = [torch.ones(1, dtype=torch.bool, device=self.device)] * 3
            bins = np.digitize(np.clip(self.ns(model_state), -1.0, 1.0), STATE_BINS) - 1
            prompt = [f"Task: {self.task.strip()}, State: {' '.join(map(str, bins))};\nAction: "]
            tok = self.tok(prompt, max_length=self.meta['tokenizer_max_length'], truncation=False,
                           padding='max_length', padding_side='right', return_tensors='pt')
            gen = torch.Generator(device='cpu').manual_seed(int(self._seed or 0))
            noise = torch.randn((1, self.horizon, self.cfg.max_action_dim), generator=gen, dtype=torch.float32).to(self.device)
            amp = torch.autocast('cuda', dtype=torch.bfloat16) if self.device.type == 'cuda' else nullcontext()
            with amp:
                padded = self.policy.model.sample_actions(
                    images, masks, tok['input_ids'].to(self.device), tok['attention_mask'].to(self.device).bool(), noise=noise)
            return self.na.inverse(padded[..., :14].float().squeeze(0).cpu().numpy())

        if self.jpeg_224:
            batch = {'observation.state': torch.from_numpy(model_state)[None], 'task': [self.task]}
            for cam, key in CAMERA_KEYS.items():
                im = to_train_image(check_frame(frames, cam), 224, jpeg=True)
                batch[f'observation.images.{key}'] = torch.from_numpy(im.copy()).permute(2, 0, 1)[None].float() / 255.0
        else:
            from lerobot.policies.utils import prepare_observation_for_inference
            obs = {'observation.state': model_state.copy(),
                   **{f'observation.images.{key}': check_frame(frames, cam).copy() for cam, key in CAMERA_KEYS.items()}}
            batch = prepare_observation_for_inference(obs, self.device, self.task, self.robot_type)
        batch = self.pre(batch)
        amp = torch.autocast('cuda', dtype=torch.bfloat16) if self.use_autocast else nullcontext()
        with amp:
            out = self.policy.predict_action_chunk(batch)
        return self.post(out).squeeze(0).float().cpu().numpy()

    def guide(self, model_prefix, delay):
        if self.is_pi05va:
            p = torch.as_tensor(self.na(model_prefix), device=self.device, dtype=torch.float32)
        else:
            p = self.normalizer._normalize_action(torch.as_tensor(model_prefix, device=self.device, dtype=torch.float32), inverse=False)
        return self.rtc_patch(self.policy.model, 'denoise_step', p, delay, x=(2, 'x_t'), t=(3, 'timestep'))
