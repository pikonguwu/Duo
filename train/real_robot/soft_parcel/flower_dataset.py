"""Read the pi05 I42 split without rewriting images, units, or time indices."""
import bisect
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

try:
    import cv2
    cv2.setNumThreads(1)
except ImportError:
    cv2 = None

CAMERAS = {'head_cam': 'rgb_static', 'left_cam': 'rgb_gripper', 'right_cam': 'rgb_third'}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


class Quantiles:
    def __init__(self, stats):
        self.lo = np.asarray(stats['q01'], np.float32)
        self.hi = np.asarray(stats['q99'], np.float32)
        self.dead = self.hi - self.lo < 1e-3
        self.rng = np.where(self.dead, 1., self.hi - self.lo).astype(np.float32)

    def __call__(self, values):
        return np.clip(np.where(self.dead, 0., 2 * (values - self.lo) / self.rng - 1), -1, 1).astype(np.float32)

    def inverse(self, values):
        return np.where(self.dead, self.lo, (values + 1) * .5 * self.rng + self.lo).astype(np.float32)

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ('lo', 'hi', 'rng', 'dead')}


class I42Dataset(Dataset):
    def __init__(self, split, root, chunk=50):
        if split not in ('train', 'val') or chunk != 50:
            raise ValueError('This run uses the exact I42 split and chunk 50')
        self.root, self.split, self.chunk = Path(root), split, chunk
        self.manifest = json.loads((self.root / 'split.json').read_text())
        stats = json.loads((self.root / 'train_stats.json').read_text())
        self.spec = json.loads((self.root / 'dataset_spec.json').read_text())
        self.norm_state = Quantiles(stats['observation.state'])
        self.norm_action = Quantiles(stats['action'])
        self.identity = {n: file_hash(self.root / n) for n in
                         ('split.json', 'train_stats.json', 'dataset_spec.json')}
        self.sessions, self.episodes, self.ends = [], [], []
        self.arrays, self.indices, self.bins = {}, {}, {}
        offset = 0
        for cache, selection in sorted(self.manifest['caches'].items()):
            if set(selection['train']) & set(selection['val']):
                raise ValueError('Overlapping train and validation episodes')
            path = self.root / cache
            meta = json.loads((path / 'cache_meta.json').read_text())
            if meta['fps'] != 30 or meta['size'] != 224 or 'warp' in str(path).lower() or 'box' in path.name.lower():
                raise ValueError('Not an I42 original-speed cache: ' + str(path))
            si = len(self.sessions)
            self.sessions.append(path)
            by_id = {int(e['episode_index']): e for e in json.loads((path / 'episodes.json').read_text())}
            for eid in sorted(selection[split]):
                ep = by_id[int(eid)]
                length = int(ep['to']) - int(ep['from'])
                if length != ep['length'] or length <= 0:
                    raise ValueError('Invalid original episode boundary')
                self.episodes.append(dict(session=si, source_episode=int(eid), source_from=int(ep['from']),
                                          source_to=int(ep['to']), start=offset, end=offset + length, task=ep['task']))
                offset += length
                self.ends.append(offset)
        self.num_frames, self.num_episodes = offset, len(self.episodes)
        expected = (992710, 111) if split == 'train' else (243000, 27)
        if (self.num_frames, self.num_episodes) != expected or len(self.sessions) != 29:
            raise ValueError('I42 split identity changed')

    def __len__(self):
        return self.num_frames

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        ep = self.episodes[bisect.bisect_right(self.ends, index)]
        return ep, ep['source_from'] + index - ep['start']

    def _arrays(self, si):
        if si not in self.arrays:
            with np.load(self.sessions[si] / 'frames.npz', allow_pickle=False) as archive:
                self.arrays[si] = {k: archive[k] for k in ('state', 'action', 'episode_index', 'frame_index')}
        return self.arrays[si]

    def _image(self, si, camera, frame):
        key = si, camera
        if key not in self.indices:
            self.indices[key] = np.load(self.sessions[si] / (camera + '.idx.npy'), mmap_mode='r', allow_pickle=False)
            self.bins[key] = np.memmap(self.sessions[si] / (camera + '.bin'), dtype=np.uint8, mode='r')
        lo, hi = self.indices[key][frame]
        encoded = np.asarray(self.bins[key][int(lo):int(hi)])
        if cv2 is None:
            import io
            from PIL import Image
            image = np.asarray(Image.open(io.BytesIO(encoded.tobytes())).convert('RGB'))
        else:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('JPEG decode failed')
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image.shape != (224, 224, 3):
            raise ValueError('Unexpected image shape')
        return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))

    def __getitem__(self, key):
        index, sample_valid = key if isinstance(key, tuple) else (key, True)
        index = int(index)
        ep, frame = self.locate(index)
        arrays = self._arrays(ep['session'])
        if int(arrays['episode_index'][frame]) != ep['source_episode']:
            raise ValueError('Episode row identity mismatch')
        rows = np.arange(frame, frame + self.chunk)
        valid = rows < ep['source_to']
        rows = np.minimum(rows, ep['source_to'] - 1)
        state, actions = arrays['state'][frame], arrays['action'][rows]
        if state.shape != (14,) or actions.shape != (50, 14) or not np.isfinite(state).all() or not np.isfinite(actions).all():
            raise ValueError('Invalid I42 numeric data')
        result = dict(proprio=torch.from_numpy(self.norm_state(state)),
                      actions=torch.from_numpy(self.norm_action(actions)),
                      action_mask=torch.from_numpy(valid & bool(sample_valid)), lang_text=ep['task'],
                      index=index, source_frame=frame, source_episode=ep['source_episode'], sample_valid=bool(sample_valid))
        result.update({dst: self._image(ep['session'], src, frame) for src, dst in CAMERAS.items()})
        return result

    def evaluation_indices(self, maximum=512):
        base, remainder = divmod(maximum, self.num_episodes)
        out = []
        for i, ep in enumerate(self.episodes):
            count = min(ep['end'] - ep['start'], base + int(i < remainder))
            out.extend(np.linspace(ep['start'], ep['end'] - 1, count, dtype=np.int64).tolist())
        return out


class EpochBatches(Sampler):
    """Every original frame appears once per epoch; extra DDP slots have zero loss."""
    def __init__(self, size, epochs, global_batch, microbatch, rank, world, seed=42, start_update=0):
        if global_batch % (microbatch * world) or not 0 <= rank < world:
            raise ValueError('Incompatible distributed batch plan')
        self.size, self.epochs, self.global_batch, self.microbatch = size, epochs, global_batch, microbatch
        self.rank, self.world, self.seed = rank, world, seed
        self.accum = global_batch // (microbatch * world)
        self.updates_per_epoch = math.ceil(size / global_batch)
        self.total_updates = self.updates_per_epoch * epochs
        self.start_update = start_update
        self._epoch, self._permutation = None, None

    def global_keys(self, update):
        if not 0 <= update < self.total_updates:
            raise IndexError(update)
        epoch, slot = divmod(update, self.updates_per_epoch)
        if self._epoch != epoch:
            self._permutation = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            self._epoch = epoch
        lo = slot * self.global_batch
        real = self._permutation[lo:lo + self.global_batch]
        return [(i, True) for i in real] + [(self._permutation[i % self.size], False)
                                               for i in range(self.global_batch - len(real))]

    def __iter__(self):
        local = self.microbatch * self.accum
        for update in range(self.start_update, self.total_updates):
            keys = self.global_keys(update)[self.rank * local:(self.rank + 1) * local]
            for pos in range(0, local, self.microbatch):
                yield keys[pos:pos + self.microbatch]

    def __len__(self):
        return (self.total_updates - self.start_update) * self.accum

    def consumed_frames(self, completed_updates):
        epochs, steps = divmod(completed_updates, self.updates_per_epoch)
        return epochs * self.size + min(steps * self.global_batch, self.size)
