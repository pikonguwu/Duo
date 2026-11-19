"""独立子进程模型桥（用于 bi-piperx-2 等机器人驱动环境与模型依赖环境冲突的场景）。

配置里不写 `worker:` 时不启用本文件；写了 `worker: {python: ..., pythonpath: [...]}` 时，
主进程跑机器人控制循环，子进程在独立 venv 里运行同一个 policies/<type>.py，通过匿名 socketpair 通信。
"""
import argparse
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _send(sock, obj):
    data = pickle.dumps(obj, protocol=5)
    sock.sendall(struct.pack('!Q', len(data)) + data)


def _recv(sock):
    def take(n):
        buf = []
        while n:
            chunk = sock.recv(n)
            if not chunk:
                raise EOFError('model worker closed unexpectedly (check worker stderr)')
            buf.append(chunk)
            n -= len(chunk)
        return b''.join(buf)
    size = struct.unpack('!Q', take(8))[0]
    if size > 64 * 1024 * 1024:
        raise ValueError(f'oversized worker message: {size} bytes')
    return pickle.loads(take(size))


class WorkerPolicy:
    """和 BasePolicy 对外接口完全一致（mode / horizon / path / rtc / describe / reset / predict / close）。"""

    def __init__(self, worker_cfg, model_cfg, rtc_dict, dit_mit):
        from dit_mit.policy import RTCConfig
        self.path = Path(model_cfg['checkpoint'])
        self.rtc = RTCConfig(**rtc_dict)
        self.sock, child = socket.socketpair()
        self.sock.settimeout(300)
        py_paths = [str(p if Path(p).is_absolute() else (ROOT / p).resolve()) for p in (worker_cfg.get('pythonpath') or [])]
        py_paths += [str(dit_mit), str(ROOT)]
        env = {**os.environ, **(worker_cfg.get('env') or {}), 'PYTHONPATH': ':'.join(py_paths),
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
        self.proc = subprocess.Popen([worker_cfg['python'], '-u', str(ROOT / 'worker.py'), '--fd', str(child.fileno())],
                                     pass_fds=[child.fileno()], env=env)
        child.close()
        try:
            _send(self.sock, {'op': 'init', 'model': model_cfg, 'rtc': rtc_dict})
            info = self._ask(None)
            self.mode, self.horizon, self._desc = info['mode'], info['horizon'], info['describe']
        except BaseException:
            self.close()
            raise
        self.sock.settimeout(120)

    def _ask(self, msg):
        if msg is not None:
            _send(self.sock, msg)
        reply = _recv(self.sock)
        if 'error' in reply:
            raise RuntimeError(f"model worker failed:\n{reply['error']}")
        return reply

    def describe(self):
        return self._desc

    def reset(self):
        self._ask({'op': 'reset'})

    def predict(self, frames, state14, prefix14=None, delay=0, seed=None):
        from dit_mit.composite import Prediction
        t0 = time.perf_counter()
        pred = self._ask({'op': 'predict', 'kw': dict(frames=frames, state14=state14, prefix14=prefix14, delay=delay, seed=seed)})['pred']
        pred['info'] = {**pred.get('info', {}), 'worker_compute_ms': round(pred['infer_ms'], 1)}
        pred['infer_ms'] = (time.perf_counter() - t0) * 1000
        return Prediction(**pred)

    def close(self):
        try:
            _send(self.sock, {'op': 'close'})
        except Exception:
            pass
        self.sock.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fd', type=int, required=True)
    sock = socket.socket(fileno=ap.parse_args().fd)
    try:
        from dit_mit.policy import RTCConfig, limit_cpu_threads
        from policies import build_policy
        limit_cpu_threads()
        init = _recv(sock)
        policy = build_policy(init['model'], RTCConfig(**init['rtc']))
        _send(sock, {'ready': True, 'mode': policy.mode, 'horizon': policy.horizon, 'describe': policy.describe()})
        while True:
            req = _recv(sock)
            if req['op'] == 'close':
                break
            if req['op'] == 'reset':
                policy.reset()
                _send(sock, {'ok': True})
            elif req['op'] == 'predict':
                _send(sock, {'pred': asdict(policy.predict(**req['kw']))})
    except Exception:
        try:
            _send(sock, {'error': traceback.format_exc()})
        except Exception:
            pass
        raise
    finally:
        sock.close()


if __name__ == '__main__':
    main()
