"""engage 时后台把头部相机写成 MP4（ffmpeg），不阻塞 30 Hz 控制循环；队列满就丢帧并记数。"""
import json
import queue
import subprocess
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np


class HeadRecorder:
    def __init__(self, out_dir, camera='head_cam', size=(640, 480), fps=30):
        self.dir = Path(out_dir) / datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path, self.camera, self.fps = self.dir / f'{camera}.mp4', camera, fps
        self.frames = self.dropped = 0
        self.queue = queue.Queue(maxsize=30)
        self.proc = subprocess.Popen(
            ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-f', 'rawvideo', '-pixel_format', 'rgb24',
             '-video_size', f'{size[0]}x{size[1]}', '-framerate', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
             '-preset', 'ultrafast', '-crf', '23', '-threads', '1', '-pix_fmt', 'yuv420p', str(self.path)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=(self.dir / 'ffmpeg.log').open('wb'))
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()
        print(f'[record] {self.path}', flush=True)

    def _encode(self):
        while (frame := self.queue.get()) is not None:
            self.proc.stdin.write(frame.tobytes())
            self.frames += 1
        self.proc.stdin.close()

    def push(self, obs):
        try:
            self.queue.put_nowait(np.ascontiguousarray(obs[self.camera], np.uint8).copy())
        except queue.Full:
            self.dropped += 1
        return obs

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=30)
        self.proc.wait(timeout=30)
        (self.dir / 'recording.json').write_text(json.dumps(
            dict(video=str(self.path), fps=self.fps, frames=self.frames, dropped=self.dropped), indent=2))
        print(f'[record] saved {self.frames} frames ({self.dropped} dropped): {self.path}', flush=True)


@contextmanager
def record_head_camera(robot, out_dir):
    """包住 robot.get_observation：每读一帧观测，顺手把头部相机画面送进编码队列。"""
    rec = HeadRecorder(out_dir)
    original = robot.get_observation
    robot.get_observation = lambda: rec.push(original())
    try:
        yield rec
    finally:
        robot.get_observation = original
        rec.close()
