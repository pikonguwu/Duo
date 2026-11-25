import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from duo_robotwin.dataset import RoboTwinDataset
from duo_robotwin.policies import routing_contract
from duo_robotwin.prepare_cache import CAMERAS, pack
from duo_robotwin.train import cache_identity, lr_scale
from flower.models.networks.transformers import FlowerAttention
from flower_robodojo.data import RoboDojoDataset, prepare
from flower_robodojo.protocol import assert_fair_pair, batch_plan, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_single_token_baseline_causal_attention():
    attention = FlowerAttention(dim=32, n_heads=4, use_rope=True).eval()
    x = torch.randn(2, 5, 32, requires_grad=True)
    triangular = torch.ones(5, 5, dtype=torch.bool).triu(1).expand(2, -1, -1)
    actual = attention(x, is_causal=True)
    explicit = attention(x, custom_attn_mask=triangular)
    torch.testing.assert_close(actual, explicit, rtol=0, atol=0)
    gradient = torch.autograd.grad(actual[:, 2].sum(), x)[0]
    assert not gradient[:, 3:].any()


def test_action_grouping_and_schedule():
    expected = {
        "physical7": [7, 7],
        "single14": [14],
        "joint12_gripper2": [12, 2],
        "semantic4": [6, 6, 1, 1],
        "scalar14": [1] * 14,
        "separate_heads": [7, 7],
    }
    recipes = json.loads((ROOT / "configs/robotwin.json").read_text())["flower"]
    assert set(recipes) == set(expected)
    for name, sizes in expected.items():
        contract = routing_contract(name)
        assert [len(group) for group in contract["action_groups"]] == sizes
        assert sorted(i for group in contract["action_groups"] for i in group) == list(range(14))
    assert routing_contract("physical7")["action_groups"] == [list(range(7)), list(range(7, 14))]
    assert routing_contract("semantic4")["state_groups"] == routing_contract("physical7")["state_groups"]
    steps = recipes["physical7"]["cosine_steps"]
    assert lr_scale(steps - 1, steps) > 0.1
    assert lr_scale(steps, steps) == 0.1


def test_robotwin_cache_integration(tmp_path):
    state = np.arange(42, dtype=np.float32).reshape(3, 14)
    images = np.zeros((3, 224, 224, 3), dtype=np.uint8)
    images[..., 0] = 250
    np.savez(tmp_path / "episode.npz", state=state, action=state + 0.5,
             **{camera: images for camera in CAMERAS})
    manifest = tmp_path / "episodes.jsonl"
    manifest.write_text(json.dumps(
        {"task_index": 0, "episode": 0, "instruction": "Adjust the bottle.", "npz": "episode.npz"}) + "\n")
    cache = tmp_path / "cache"
    assert pack(manifest, cache, tasks=1, per_task=1)["frames"] == 3
    dataset = RoboTwinDataset(cache, chunk=4)
    item = dataset[2]
    assert item["actions"].shape == (4, 14)
    assert item["action_mask"].tolist() == [True, False, False, False]
    assert torch.equal(item["actions"][0], item["actions"][-1])
    assert item["rgb_third"].shape == (3, 224, 224)
    assert item["rgb_third"][0].float().mean() > 240
    assert item["lang_text"] == "Adjust the bottle."
    saved_signature = cache_identity(cache)
    path = cache / "cam_high.bin"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        last = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([last[0] ^ 1]))
    assert cache_identity(cache) != saved_signature
    with pytest.raises(FileExistsError):
        pack(manifest, cache, tasks=1, per_task=1)


def test_robodojo_meta_alignment_and_video_readback(tmp_path):
    root = tmp_path / "raw"
    (root / "meta").mkdir(parents=True)
    cams = [f"observation.images.{cam}" for cam in CAMERAS]
    info = {
        "codebase_version": "v2.1", "total_episodes": 1, "total_tasks": 1,
        "total_frames": 3, "fps": 25, "chunks_size": 1,
        "data_path": "episode_{episode_index}.parquet",
        "video_path": "{video_key}.mp4",
        "features": {cam: {} for cam in cams},
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/episodes.jsonl").write_text('{"episode_index":0,"length":3}\n')
    (root / "meta/tasks.jsonl").write_text('{"task_index":0,"task":"Adjust the bottle."}\n')
    states = np.arange(42, dtype=np.float32).reshape(3, 14) / 50
    actions = states[[1, 2, 2]]
    columns = {
        "observation.state": states.tolist(), "action": actions.tolist(),
        "timestamp": [0, 0.04, 0.08], "frame_index": [0, 1, 2],
        "episode_index": [0, 0, 0], "task_index": [0, 0, 0],
    }
    parquet = root / "episode_0.parquet"
    pq.write_table(pa.table(columns), parquet)
    for cam in cams:
        with av.open(str(root / f"{cam}.mp4"), "w") as container:
            stream = container.add_stream("libx264", rate=25)
            stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
            for _ in range(3):
                image = np.full((32, 32, 3), 240, np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    prepared = tmp_path / "prepared"
    assert prepare(root, prepared, expected_episodes=1, expected_tasks=1)["total_frames"] == 3
    with RoboDojoDataset(prepared / "manifest.json", chunk=4) as dataset:
        dataset.verify(full_sources=True)
        item = dataset[1]
        assert item["action_mask"].tolist() == [True, True, False, False]
        assert item["rgb_third"].shape == (3, 224, 224)
        assert item["rgb_third"].float().mean() > 220
        assert dataset.valid_steps(np.arange(3)).tolist() == [3, 2, 1]
    columns["action"] = states.tolist()
    pq.write_table(pa.table(columns), parquet)
    with pytest.raises(ValueError, match="next-frame absolute-action"):
        prepare(root, tmp_path / "bad", expected_episodes=1, expected_tasks=1)


def test_robodojo_paired_recipes():
    base = load_config(ROOT / "configs/robodojo/baseline.json")
    duo = load_config(ROOT / "configs/robodojo/duo.json")
    assert_fair_pair(base, duo)
    assert batch_plan(512, 4, 32)["accumulation"] == 4
    with pytest.raises(ValueError):
        batch_plan(512, 3, 32)
