"""DiT / DINO-DiT / Duo / ICL DiT（YYQ/WBX dit_mit 的 BimanualPolicy，本身已实现单位识别、predict、RTC、平滑）。

checkpoint: 单个 .pt（双臂联合）；或者不写 checkpoint，改写 left: / right: 两个单臂 .pt。
"""
from dit_mit.composite import BimanualPolicy

from .base import resolve_path


def Policy(m, rtc):
    device = m.get('device', 'cuda')
    joint = str(resolve_path(m['checkpoint'])) if m.get('checkpoint') else None
    left = str(resolve_path(m['left'])) if m.get('left') else None
    right = str(resolve_path(m['right'])) if m.get('right') else None
    bf16 = bool(m.get('bf16', device != 'cpu'))
    policy = BimanualPolicy(joint=joint, left=left, right=right, rtc=rtc,
                            smooth_window=int(m.get('smooth_window', 0)), bf16=bf16,
                            sample_steps=m.get('sample_steps'), device=device)
    policy.path = resolve_path(joint or left or right)
    return policy
