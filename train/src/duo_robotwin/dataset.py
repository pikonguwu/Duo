"""Use the existing FLOWER frame cache with RoboTwin's three cameras."""
from pathlib import Path

import numpy as np

from .frame_cache import FrameCacheDataset


class RoboTwinDataset(FrameCacheDataset):
    def __init__(self, cache, chunk=50, episodes=None):
        super().__init__(cache, "cam_high", "cam_left_wrist", chunk=chunk,
                         episodes=episodes, splice_prob=0.0)
        self.idx["cam_right_wrist"] = np.load(Path(cache) / "cam_right_wrist.idx.npy")

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["rgb_third"] = self._image("cam_right_wrist", item["index"])
        return item
