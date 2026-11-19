"""
Dataset over the JPEG frame cache produced by build_frame_cache.py.

Each item:
  rgb_static   uint8 (3,S,S)   first cam  (default: left wrist)
  rgb_gripper  uint8 (3,S,S)   second cam (default: right wrist)
  proprio      float (Ds,)     normalized to [-1,1]
  actions      float (H,Da)    normalized to [-1,1], chunk of H future actions starting at the current frame
  action_mask  bool  (H,)      False where the chunk ran past the episode end (padded with the last action)
  lang_text    str
  index        int
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import cv2
    cv2.setNumThreads(1)
    _HAS_CV2 = True
except Exception:  # pragma: no cover
    _HAS_CV2 = False
    from PIL import Image
    import io


class Normalizer:
    """Map physical units -> [-1,1] using q01/q99 (pi0 convention), with clipping; inverse for deploy."""

    def __init__(self, stats: dict, mode: str = "q99", eps: float = 1e-3):
        lo = np.array(stats["q01" if mode == "q99" else "min"], dtype=np.float32)
        hi = np.array(stats["q99" if mode == "q99" else "max"], dtype=np.float32)
        rng = hi - lo
        dead = rng < eps          # constant dims (e.g. right gripper state == 0) -> identity around lo
        rng = np.where(dead, 1.0, rng)
        self.lo, self.hi, self.rng, self.dead = lo, hi, rng, dead

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = 2.0 * (x - self.lo) / self.rng - 1.0
        y = np.where(self.dead, 0.0, y)
        return np.clip(y, -1.0, 1.0).astype(np.float32)

    def inverse(self, y):
        if isinstance(y, torch.Tensor):
            lo = torch.as_tensor(self.lo, device=y.device); rng = torch.as_tensor(self.rng, device=y.device)
            dead = torch.as_tensor(self.dead, device=y.device)
            x = (y + 1.0) * 0.5 * rng + lo
            return torch.where(dead, lo, x)
        x = (y + 1.0) * 0.5 * self.rng + self.lo
        return np.where(self.dead, self.lo, x)

    def to_dict(self):
        return {"lo": self.lo.tolist(), "hi": self.hi.tolist(), "rng": self.rng.tolist(), "dead": self.dead.tolist()}


def decode_jpeg(buf: np.ndarray) -> np.ndarray:
    if _HAS_CV2:
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return np.asarray(Image.open(io.BytesIO(buf.tobytes())).convert("RGB"))


class FrameCacheDataset(Dataset):
    def __init__(self, cache_dir, static_cam, gripper_cam, chunk=50, episodes=None,
                 norm_mode="q99", lang_override=None, stride=1, splice_prob=0.0, seed=0,
                 splice_pairs="splice_pairs.npy"):
        self.dir = Path(cache_dir)
        self.meta = json.loads((self.dir / "cache_meta.json").read_text())
        self.size = int(self.meta["size"])
        self.cams = (static_cam, gripper_cam)
        for c in self.cams:
            assert c in self.meta["cams"], f"{c} not in cache cams {self.meta['cams']}"
        fr = np.load(self.dir / "frames.npz")
        self.state = fr["state"]
        self.action = fr["action"]
        self.ep_of = fr["episode_index"]
        self.frame_of = fr["frame_index"]
        self.episodes = {e["episode_index"]: e for e in json.loads((self.dir / "episodes.json").read_text())}
        stats = json.loads((self.dir / "norm_stats.json").read_text())
        self.norm_state = Normalizer(stats["state"], norm_mode)
        self.norm_action = Normalizer(stats["action"], norm_mode)
        self.chunk = int(chunk)
        self.lang_override = lang_override
        self.idx = {c: np.load(self.dir / f"{c}.idx.npy") for c in self.cams}
        self._bins = {}
        # frame selection
        eps = sorted(self.episodes) if episodes is None else sorted(set(episodes))
        sel = []
        for e in eps:
            ep = self.episodes[e]
            sel.append(np.arange(ep["from"], ep["to"], stride))
        self.frames = np.concatenate(sel) if sel else np.zeros(0, dtype=np.int64)
        self.ep_list = eps
        # pre-normalize tabular data once (cheap)
        self.state_n = self.norm_state(self.state)
        self.action_n = self.norm_action(self.action)
        # ---- splice augmentation: left half of frame A + right half of frame B (different cycles).
        # Pairs come from build_splice_index.py (collision-filtered). Only pairs whose BOTH frames belong to
        # the selected episodes are used, so val episodes never leak into training through a splice.
        self.splice_prob = float(splice_prob)
        self.seed = int(seed)
        self.pairs = np.zeros((0, 2), dtype=np.int64)
        if self.splice_prob > 0:
            pp = self.dir / splice_pairs
            assert pp.exists(), f"splice_prob>0 but {pp} missing; run the index builder first"
            self.splice_pairs_file = str(pp)
            pairs = np.load(pp)
            ok = np.isin(self.ep_of[pairs[:, 0]], eps) & np.isin(self.ep_of[pairs[:, 1]], eps)
            self.pairs = pairs[ok]
            assert len(self.pairs) > 0, "no splice pairs inside the selected episodes"

    def _bin(self, cam):
        if cam not in self._bins:  # opened lazily in each worker
            self._bins[cam] = np.memmap(self.dir / f"{cam}.bin", dtype=np.uint8, mode="r")
        return self._bins[cam]

    def __len__(self):
        return len(self.frames)

    def _image(self, cam, gi):
        a, b = self.idx[cam][gi]
        buf = np.asarray(self._bin(cam)[a:b])
        im = decode_jpeg(buf)
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))  # uint8 CHW

    def _chunk(self, gi):
        """Normalized action chunk starting at gi, padded to H with its last row; plus validity mask."""
        ep = self.episodes[int(self.ep_of[gi])]
        H = self.chunk
        n_valid = min(H, ep["to"] - gi)
        acts = self.action_n[gi:gi + n_valid]
        if n_valid < H:
            acts = np.concatenate([acts, np.repeat(acts[-1:], H - n_valid, axis=0)], axis=0)
        mask = np.zeros(H, dtype=bool); mask[:n_valid] = True
        return acts, mask, ep

    def _rng(self):
        """Per-worker RNG re-seeded whenever the DataLoader hands the worker a new base seed (every epoch), so a
        given frame is spliced with different partners - and sometimes not spliced - across epochs."""
        cur = torch.initial_seed()
        if getattr(self, "_rng_key", None) != cur:
            self._rng_key = cur
            self._rng_obj = np.random.default_rng([cur, self.seed])
        return self._rng_obj

    def __getitem__(self, i):
        gi = int(self.frames[i])
        spliced = 0
        gj = gi
        if self.splice_prob > 0:
            rng = self._rng()
            if rng.random() < self.splice_prob:
                gi, gj = (int(x) for x in self.pairs[rng.integers(len(self.pairs))])
                spliced = 1
        acts_l, mask_l, ep = self._chunk(gi)
        if spliced:
            acts_r, mask_r, _ = self._chunk(gj)
            acts = np.concatenate([acts_l[:, :7], acts_r[:, 7:]], axis=1)
            mask = mask_l & mask_r
            proprio = np.concatenate([self.state_n[gi][:7], self.state_n[gj][7:]]).astype(np.float32)
        else:
            acts, mask, proprio = acts_l, mask_l, self.state_n[gi]
        return {
            "rgb_static": self._image(self.cams[0], gi),      # left wrist  <- frame gi
            "rgb_gripper": self._image(self.cams[1], gj),     # right wrist <- frame gj (== gi unless spliced)
            "proprio": torch.from_numpy(np.ascontiguousarray(proprio)),
            "actions": torch.from_numpy(np.ascontiguousarray(acts)),
            "action_mask": torch.from_numpy(mask),
            "lang_text": self.lang_override or ep.get("task") or "Sort the packages.",
            "index": gi,
            "index_r": gj,
            "spliced": spliced,
        }


def split_episodes(cache_dir, val_frac=0.05, val_min=3, seed=0):
    eps = sorted(e["episode_index"] for e in json.loads((Path(cache_dir) / "episodes.json").read_text()))
    rng = np.random.RandomState(seed)
    n_val = max(val_min, int(round(len(eps) * val_frac)))
    val = sorted(rng.choice(eps, size=min(n_val, len(eps)), replace=False).tolist())
    train = [e for e in eps if e not in set(val)]
    return train, val
