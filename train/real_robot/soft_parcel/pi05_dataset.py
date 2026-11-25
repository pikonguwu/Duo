"""Read the exact I42 original-speed frame caches for standard pi0.5 training."""
import bisect
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
    cv2.setNumThreads(1)
except ImportError:
    cv2 = None
    from PIL import Image

CAMERA_MAP = {
    'head_cam': 'observation.images.base_0_rgb',
    'left_cam': 'observation.images.left_wrist_0_rgb',
    'right_cam': 'observation.images.right_wrist_0_rgb',
}

def decode_jpeg(encoded):
    if cv2 is not None:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError('I42 JPEG cache frame could not be decoded')
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(io.BytesIO(encoded.tobytes())).convert('RGB'))

class I42Dataset(Dataset):
    def __init__(self, root, split='train', chunk_size=50):
        self.root = Path(root)
        self.split = split
        self.chunk_size = int(chunk_size)
        if split not in {'train', 'val'} or self.chunk_size < 1:
            raise ValueError('Invalid I42 split or action chunk size')
        manifest = json.loads((self.root / 'split.json').read_text())
        stats = json.loads((self.root / 'train_stats.json').read_text())
        spec = json.loads((self.root / 'dataset_spec.json').read_text())
        self.sessions = []
        self.episode_records = []
        self._ends = []
        self._arrays = {}
        self._indices = {}
        self._bins = {}
        offset = 0
        for cache, selection in sorted(manifest['caches'].items()):
            p = self.root / cache
            cm = json.loads((p / 'cache_meta.json').read_text())
            if cm['fps'] != 30 or cm['size'] != 224 or 'warp' in cache.lower() or 'box' in p.name.lower():
                raise ValueError('Cache differs from the I42 original-speed recipe: ' + cache)
            cache_index = len(self.sessions)
            self.sessions.append({'path': p, 'name': p.name.removeprefix('s_'), 'meta': cm})
            by_id = {int(e['episode_index']): e for e in json.loads((p / 'episodes.json').read_text())}
            for ep_id in sorted(selection[split]):
                e = by_id[int(ep_id)]
                length = int(e['length'])
                if int(e['to']) - int(e['from']) != length:
                    raise ValueError('Inconsistent original episode boundary')
                self.episode_records.append({'dataset_from_index': offset, 'dataset_to_index': offset + length, 'source_from': int(e['from']), 'source_to': int(e['to']), 'source_episode_index': int(ep_id), 'session_index': cache_index, 'source_session': p.name.removeprefix('s_'), 'task': e['task'], 'length': length})
                offset += length
                self._ends.append(offset)
        self.num_frames = offset
        self.num_episodes = len(self.episode_records)
        self.episodes = list(range(self.num_episodes))
        # Metadata indices already refer to the selected dataset, so no mapping
        # from omitted validation frames is needed by EpisodeAwareSampler.
        self.absolute_to_relative_idx = None
        features = {
            'observation.state': spec['state_feature'],
            'action': spec['action_feature'],
            **{name: {'dtype': 'video', 'shape': [224, 224, 3], 'names': ['height', 'width', 'channels']} for name in CAMERA_MAP.values()},
        }
        self.meta = SimpleNamespace(
            features=features, stats=stats, camera_keys=list(CAMERA_MAP.values()),
            fps=30, has_language_columns=False, repo_id='local/I42_original_speed',
            root=self.root, total_episodes=self.num_episodes, total_frames=self.num_frames,
            episodes={key: [e[key] for e in self.episode_records] for key in ['dataset_from_index', 'dataset_to_index']},
        )

    def __len__(self):
        return self.num_frames

    def _load_arrays(self, session_index):
        if session_index not in self._arrays:
            p = self.sessions[session_index]['path']
            with np.load(p / 'frames.npz', allow_pickle=False) as f:
                self._arrays[session_index] = {k: f[k] for k in ['state', 'action', 'episode_index', 'frame_index', 'timestamp', 'task_index']}
        return self._arrays[session_index]

    def _image(self, session_index, camera, frame):
        key = (session_index, camera)
        if key not in self._indices:
            p = self.sessions[session_index]['path']
            self._indices[key] = np.load(p / (camera + '.idx.npy'), mmap_mode='r', allow_pickle=False)
            self._bins[key] = np.memmap(p / (camera + '.bin'), dtype=np.uint8, mode='r')
        start, end = self._indices[key][frame]
        image = decode_jpeg(np.asarray(self._bins[key][int(start):int(end)]))
        if image.shape != (224, 224, 3):
            raise ValueError('Unexpected I42 decoded image shape: ' + str(image.shape))
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += self.num_frames
        if not 0 <= index < self.num_frames:
            raise IndexError(index)
        ordinal = bisect.bisect_right(self._ends, index)
        episode = self.episode_records[ordinal]
        si = episode['session_index']
        frame = episode['source_from'] + index - episode['dataset_from_index']
        arrays = self._load_arrays(si)
        assert int(arrays['episode_index'][frame]) == episode['source_episode_index']
        action_rows = np.arange(frame, frame + self.chunk_size)
        padded = action_rows >= episode['source_to']
        action_rows = np.minimum(action_rows, episode['source_to'] - 1)
        item = {
            'observation.state': torch.from_numpy(np.ascontiguousarray(arrays['state'][frame]).copy()),
            'action': torch.from_numpy(np.ascontiguousarray(arrays['action'][action_rows]).copy()),
            'action_is_pad': torch.from_numpy(padded),
            'task': episode['task'],
            'index': index,
            'episode_index': ordinal,
            'frame_index': int(arrays['frame_index'][frame]),
            'timestamp': float(arrays['timestamp'][frame]),
            'source_session': episode['source_session'],
            'source_episode_index': episode['source_episode_index'],
        }
        item.update({out: self._image(si, cam, frame) for cam, out in CAMERA_MAP.items()})
        return item

    def evaluation_subset_indices(self, maximum):
        if maximum <= 0 or maximum >= self.num_frames:
            return list(range(self.num_frames))
        base, remainder = divmod(int(maximum), self.num_episodes)
        selected = []
        for i, e in enumerate(self.episode_records):
            count = min(e['length'], base + int(i < remainder))
            if count:
                selected.extend(np.linspace(e['dataset_from_index'], e['dataset_to_index'] - 1, count, dtype=np.int64).tolist())
        return selected

def make_train_eval_datasets(cfg):
    root = Path(cfg.dataset.root)
    train = I42Dataset(root, 'train', cfg.policy.chunk_size)
    val = I42Dataset(root, 'val', cfg.policy.chunk_size) if cfg.eval_steps > 0 else None
    assert (train.num_episodes, train.num_frames) == (111, 992710)
    if val is not None:
        assert (val.num_episodes, val.num_frames) == (27, 243000)
    return train, val
