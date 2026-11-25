"""所有模型共用的部分：单位与维度布局换算、输入检查、随机种子、RTC 引导、SavGol 平滑、限位与输出检查。

新模型只需继承 BasePolicy，实现两个方法：
    infer(frames, model_state) -> (horizon, 14) 模型单位下的绝对动作
    guide(model_prefix, delay) -> RTC 引导的 context manager（不支持 RTC 就不实现，配置里 rtc.enabled: false）
"""
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from dit_mit import JOINT_IDX
from dit_mit import rtc as rtc_math
from dit_mit.composite import Prediction

ROOT = Path(__file__).resolve().parent.parent
CAMERAS = ('head_cam', 'left_cam', 'right_cam')
GRIP_IDX = [6, 13]
PIPERX_LIMITS = np.array(
    [(-154, 154), (0, 195), (-175, 0), (-90, 90), (-90, 90), (-165, 165), (0, 100)] * 2, dtype=np.float32
)


def resolve_path(p):
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path).resolve()


def check_frame(frames, name):
    frame = np.asarray(frames[name])
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f'{name}: expected HxWx3 uint8 RGB, got {frame.shape}/{frame.dtype}')
    return frame


class Units:
    """硬件固定是 [L6°, L夹爪mm, R6°, R夹爪mm]；这里负责在模型边界做单位和维度顺序换算。
    - deg_mm               : [L6°, Lg_mm, R6°, Rg_mm]（默认，sp0 模型）
    - rad_ratio            : [L6_rad, Lg_0..1, R6_rad, Rg_0..1] (interleaved left/right order)
    - rad_ratio_contiguous : [L6_rad, R6_rad, Lg_0..1, Rg_0..1]（12 关节在前、2 夹爪在后，如 bp2 FLOWER / QRDF）
    """
    SCHEMAS = ('deg_mm', 'rad_ratio', 'rad_ratio_contiguous')

    def __init__(self, name='deg_mm'):
        if name not in self.SCHEMAS:
            raise ValueError(f'unknown units {name!r}; choose from {self.SCHEMAS}')
        self.name = name
        self.joint_dims = list(range(12)) if name == 'rad_ratio_contiguous' else list(JOINT_IDX)

    def to_model(self, x):
        x = np.asarray(x, np.float32)
        if self.name == 'deg_mm':
            return x.copy()
        if self.name == 'rad_ratio':
            out = x.copy()
            out[..., JOINT_IDX] = np.deg2rad(x[..., JOINT_IDX])
            out[..., GRIP_IDX] = x[..., GRIP_IDX] / 100.0
            return out
        return np.concatenate([np.deg2rad(x[..., JOINT_IDX]), x[..., GRIP_IDX] / 100.0], axis=-1).astype(np.float32)

    def to_hardware(self, x):
        x = np.asarray(x, np.float32)
        if self.name == 'deg_mm':
            return x.copy()
        out = np.empty_like(x, dtype=np.float32)
        if self.name == 'rad_ratio':
            out[..., JOINT_IDX] = np.rad2deg(x[..., JOINT_IDX])
            out[..., GRIP_IDX] = x[..., GRIP_IDX] * 100.0
        else:
            out[..., JOINT_IDX] = np.rad2deg(x[..., :12])
            out[..., GRIP_IDX] = x[..., 12:14] * 100.0
        return out


class BasePolicy:
    horizon = 50

    def __init__(self, m, rtc, default_units='deg_mm'):
        self.m, self.rtc = m, rtc
        self.path = resolve_path(m['checkpoint'])
        self.units = Units(m.get('units', default_units))
        self.task = m.get('task', 'Sort these packages')
        self.smooth_window = int(m.get('smooth_window', 0))
        self.clip_limits = bool(m.get('clip_limits', False))
        self.zero_model_dims = list(m.get('zero_model_dims') or [])
        self._seed = 0
        self.mode = f"{m['type']}:{self.path.parent.name}/{self.path.name}"

    def describe(self):
        r = self.rtc
        return [('model', f"{self.m['type']}  {self.path}"), ('task', self.task),
                ('units', f'model={self.units.name} -> hardware=deg_mm (50x14)'),
                ('RTC', f'on (horizon {r.execution_horizon}, weight {r.max_guidance_weight}, {r.schedule}, '
                        f"grippers {'guided' if r.guide_grippers else 'free'})" if r.enabled else 'off'),
                ('smoothing', f'SavGol window {self.smooth_window}, joints only' if self.smooth_window else 'off')]

    def reset(self):
        pass

    def infer(self, frames, model_state):
        raise NotImplementedError

    def guide(self, model_prefix, delay):
        raise NotImplementedError(f"{self.m['type']} has no RTC; set rtc.enabled: false")

    @torch.inference_mode()
    def predict(self, frames, state14, prefix14=None, delay=0, seed=None):
        state = np.asarray(state14, np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError('invalid 14-d robot state')
        self._seed = seed
        if seed is not None:
            torch.manual_seed(int(seed))
        n = 0 if prefix14 is None else min(len(prefix14), self.horizon)
        guided = bool(self.rtc.enabled and n)
        started = time.perf_counter()
        model_state = self.units.to_model(state)
        ctx = self.guide(self.units.to_model(prefix14[:n]), delay) if guided else nullcontext()
        with ctx:
            raw_model = np.asarray(self.infer(frames, model_state), np.float32)
        if self.zero_model_dims:
            raw_model = raw_model.copy()
            raw_model[:, self.zero_model_dims] = 0.0
        chunk = self.units.to_hardware(raw_model)
        if self.smooth_window:
            from scipy.signal import savgol_filter
            chunk[:, JOINT_IDX] = savgol_filter(chunk[:, JOINT_IDX], self.smooth_window, 2, axis=0, mode='interp')
        if self.clip_limits:
            chunk = np.clip(chunk, PIPERX_LIMITS[:, 0], PIPERX_LIMITS[:, 1])
        if chunk.shape != (self.horizon, 14) or not np.isfinite(chunk).all():
            raise ValueError(f'invalid model output {chunk.shape}; nothing will be sent')
        return Prediction(chunk, (time.perf_counter() - started) * 1000, state,
                          prefix_len=n if guided else 0, delay=int(delay), guided=guided)

    @contextmanager
    def rtc_patch(self, owner, name, prefix, delay, x=(0, 'x'), t=(1, 't')):
        """把 owner.name（flow 模型的速度函数 v = f(..., x_t, t, ...)）临时换成带 RTC 引导的版本。"""
        original = getattr(owner, name)
        dims = list(range(14)) if self.rtc.guide_grippers else self.units.joint_dims

        def pick(args, kwargs, spec):
            return args[spec[0]] if len(args) > spec[0] else kwargs[spec[1]]

        def guided(*args, **kwargs):
            v = original(*args, **kwargs)
            x_t, step = pick(args, kwargs, x), float(pick(args, kwargs, t).reshape(-1)[0])
            total, n = x_t.shape[-2], min(len(prefix), x_t.shape[-2])
            target = torch.zeros_like(x_t, dtype=torch.float32)
            target[:, :n, :14] = prefix[:n].to(x_t.device, torch.float32)
            temporal = rtc_math.prefix_weights(delay, min(self.rtc.execution_horizon, n), total, self.rtc.schedule).to(x_t.device)
            temporal[n:] = 0
            weights = torch.zeros(x_t.shape[-2:], device=x_t.device)
            weights[:, dims] = temporal[:, None]
            v = v.float()
            return rtc_math.guided_velocity(v, x_t.float() - step * v, 1.0 - step, target, weights,
                                            self.rtc.max_guidance_weight, sign=-1.0)

        setattr(owner, name, guided)
        try:
            yield
        finally:
            setattr(owner, name, original)
