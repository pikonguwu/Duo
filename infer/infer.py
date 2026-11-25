"""通用真机推理入口（支持 single-piperx-0 与 bi-piperx-2）。换模型 = 换一个 configs/*.yaml。

    ./run.sh configs/<name>.yaml                    # offline：只加载模型、假输入推理三次，不连机器人
    ./run.sh configs/<name>.yaml --device cpu       # offline 强制走 CPU（GPU 正忙时验收新配置）
    ./run.sh configs/<name>.yaml --mode dry         # 连相机和关节，推理照跑，不发任何指令
    ./run.sh configs/<name>.yaml --mode engage      # 先回起始位姿，再交给模型
    ./run.sh configs/<name>.yaml --print            # 只打印配置
"""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg.setdefault('name', Path(path).stem)
    for key, value in (cfg.get('env') or {}).items():
        os.environ.setdefault(key, str(value))
    return cfg


def add_paths(paths):
    for p in reversed(paths or []):
        full = str(p if Path(p).is_absolute() else (ROOT / p).resolve())
        if full not in sys.path:
            sys.path.insert(0, full)


def load_start_pose(path):
    from policies.base import PIPERX_LIMITS
    record = json.loads((ROOT / path).read_text())
    pose = np.asarray(record['action_target'], np.float32)
    assert pose.shape == (14,) and np.isfinite(pose).all(), 'start pose must be 14 finite numbers'
    lo, hi = PIPERX_LIMITS[:, 0], PIPERX_LIMITS[:, 1]
    assert np.all((lo <= pose) & (pose <= hi)), f'start pose outside PiperX joint limits: {pose.tolist()}'
    return pose, record


@contextmanager
def hardware_guard(preset):
    """防重入锁 + CAN 口状态检查 + 可选暂停抢占头相机的后台采集服务（退出时恢复）。"""
    lock_file = (ROOT / 'run.lock').open('a')
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise RuntimeError('another inference instance is already holding run.lock') from e
    for iface in ('can0', 'can1'):
        state = Path(f'/sys/class/net/{iface}/operstate')
        if state.is_file() and state.read_text().strip() != 'up':
            raise RuntimeError(f'{iface} is not up')
    svc = preset.get('pause_service')
    was_active = bool(svc) and subprocess.call(['systemctl', '--user', 'is-active', '--quiet', svc]) == 0
    if was_active:
        print(f'[guard] pausing {svc} while cameras are in use', flush=True)
        subprocess.run(['systemctl', '--user', 'stop', svc], check=True)
    try:
        yield
    finally:
        if was_active:
            subprocess.run(['systemctl', '--user', 'start', svc], check=False)
        lock_file.close()


def preflight(policy, rig, seed):
    """在只读 rig 上用真实观测推理两次，检查第一步动作离当前姿态有多远。"""
    from dit_mit import JOINT_IDX
    from dit_mit.robot_io import max_motor_temp, split_observation
    frames, state = split_observation(rig.get_observation())
    preds = [policy.predict(frames, state, seed=seed) for _ in range(2)]
    temp, where = max_motor_temp(rig)
    return dict(state=state.round(2).tolist(),
                first_action_delta_deg=round(float(np.abs(preds[-1].chunk[0, JOINT_IDX] - state[JOINT_IDX]).max()), 2),
                infer_ms=[round(p.infer_ms, 1) for p in preds], max_motor_temp=temp, temp_at=where, health=rig.get_health())


def check_health(report, limit_c):
    temp = report['max_motor_temp']
    if temp is None or temp >= limit_c:
        raise RuntimeError(f"motor temperature unavailable or too hot: {temp} at {report['temp_at']}")
    for side in ('left', 'right'):
        status = report['health'].get(side, {}).get('arm_status', {})
        if status.get('arm_status') != 0 or status.get('err_code') != 0:
            raise RuntimeError(f'{side} arm feedback missing or faulted: {report["health"].get(side)}')


def offline(policy, pose, seed):
    """不连硬件：黑图 + 起始位姿 + RTC 引导各测一轮，确认模型加载、单位换算、输出形状都正常。"""
    frames = {k: np.zeros((480, 640, 3), np.uint8) for k in ('head_cam', 'left_cam', 'right_cam')}
    p1 = policy.predict(frames, pose, seed=seed)
    p2 = policy.predict(frames, pose, seed=seed)
    p_rtc = policy.predict(frames, pose, prefix14=p2.chunk[10:].copy(), delay=3, seed=seed)
    print(json.dumps(dict(chunk_shape=list(p2.chunk.shape), guided=p_rtc.guided,
                          infer_ms=[round(x.infer_ms, 1) for x in (p1, p2, p_rtc)],
                          first_action=p2.chunk[0].round(2).tolist()), indent=2))
    print('[offline] OK')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config')
    p.add_argument('--mode', choices=['offline', 'dry', 'engage'], default='offline')
    p.add_argument('--duration', type=float, help='秒；0 = 一直跑到 Ctrl-C（默认取配置 run.duration_s）')
    p.add_argument('--device', help='覆盖 model.device（例如 --device cpu）')
    p.add_argument('--print', dest='show', action='store_true')
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.device:
        cfg['model']['device'] = a.device
        if a.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if a.show:
        print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)); return

    preset = yaml.safe_load((ROOT / cfg['rig']).read_text())
    dit_mit = cfg.get('dit_mit') or preset.get('dit_mit')
    add_paths([*(cfg.get('pythonpath') or []), dit_mit, ROOT])

    from dit_mit.policy import RTCConfig, limit_cpu_threads
    from policies import build_policy
    from worker import WorkerPolicy

    run = dict(cfg.get('run') or {})
    if a.duration is not None:
        run['duration_s'] = a.duration
    if run.get('duration_s', 60) == 0:
        run['duration_s'] = math.inf
    pose, pose_record = load_start_pose(cfg['start_pose'])
    rtc = RTCConfig(**(cfg.get('rtc') or {'enabled': False}))

    limit_cpu_threads()
    policy = WorkerPolicy(cfg['worker'], cfg['model'], asdict(rtc), dit_mit) if cfg.get('worker') else build_policy(cfg['model'], rtc)
    try:
        for k, v in policy.describe():
            print(f'{k}: {v}', flush=True)
        seed = run.get('seed', 0)
        if a.mode == 'offline':
            return offline(policy, pose, seed)

        from lerobot.cameras.zmq.configuration_zmq import ZMQCameraConfig  # noqa: F401  注册 zmq 相机类型
        from dit_mit.robot_io import ReadOnlyRig, make_robot
        from dit_mit.runner import Runner, RunOptions
        from recorder import record_head_camera

        stamp = time.strftime('%Y%m%d_%H%M%S')
        log_dir = ROOT / 'logs' / cfg['name'] / f'{stamp}_{a.mode}'
        log_dir.mkdir(parents=True, exist_ok=True)
        opt = RunOptions(mode=a.mode, log_dir=str(log_dir), **run)
        meta = dict(model=cfg['name'], config=cfg, checkpoint=str(policy.path), start_pose_source=pose_record)

        with hardware_guard(preset):
            rig = ReadOnlyRig(preset)
            try:
                rig.connect()
                report = preflight(policy, rig, seed)
                (log_dir / 'preflight.json').write_text(json.dumps(report, indent=2, default=str))
                print(f"[preflight] infer {report['infer_ms']} ms, first action moves {report['first_action_delta_deg']} deg", flush=True)
                if a.mode == 'dry':
                    summary = Runner(rig, policy, opt, meta=meta).run()
                    if summary.get('aborted'):
                        raise RuntimeError(summary['aborted'])
                    return
                check_health(report, opt.motor_temp_stop_c)
            finally:
                rig.disconnect()

            robot = make_robot(preset)
            with record_head_camera(robot, ROOT / 'recordings' / cfg['name']) as rec:
                try:
                    robot.connect()
                    print('[engage] moving to start pose, then the policy takes over. Ctrl-C = hold here.', flush=True)
                    summary = Runner(robot, policy, opt, start_pose=pose, meta={**meta, 'head_video': str(rec.path)}).run()
                    if summary.get('aborted'):
                        raise RuntimeError(summary['aborted'])
                finally:
                    if robot.is_connected:
                        try:
                            from dit_mit import STATE_KEYS
                            obs = robot.get_observation()
                            robot.send_action({k: obs[k] for k in STATE_KEYS})
                        finally:
                            robot.disconnect()
    finally:
        if hasattr(policy, 'close'):
            policy.close()


if __name__ == '__main__':
    main()
