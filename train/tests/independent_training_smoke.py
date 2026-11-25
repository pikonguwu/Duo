
"""Independent offline CPU checks. Run this script from the Duo source root."""
from argparse import Namespace
from pathlib import Path
import json
import random
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytorch_lightning as pl
from timm.layers import Mlp
import torch
from torch import nn

from duo_robotwin import train as twin
from duo_robotwin.action_groups import ARM_GROUPS
from duo_robotwin.dataset import RoboTwinDataset
from duo_robotwin.grouped import FlowerSharedDuo as Grouped
from duo_robotwin.legacy import FlowerSharedDuo as Legacy
from duo_robotwin.model import FlowerBimanual
from duo_robotwin.policies import ACTION_GROUPS, LEGACY_GROUPS
from duo_robotwin.prepare_cache import pack
from duo_robotwin.separate import FlowerSeparateDuo
from duo_robotwin.shared import FlowerSharedDuo
from flower.models.networks.transformers import FlowBlock, SharedAdaLNController, TimestepEmbedder, FreqEmbedder
from flower_robodojo import train as dojo
from flower_robodojo.data import RoboDojoDataset, prepare
from flower_robodojo.model import FlowerHead
from flower_robodojo.protocol import batch_plan, load_config

torch.set_num_threads(2)


def tiny_base(self, vlm_path, **kw):
    pl.LightningModule.__init__(self)
    dim = kw["dit_dim"]
    self.chunk = kw["chunk"]
    self.freeze_vlm = kw["freeze_vlm"]
    self.num_sampling_steps = kw["num_sampling_steps"]
    self.vlm = nn.Linear(dim, dim)
    self.action_encoders = nn.ModuleDict({"bimanual_nav": Mlp(16, dim, dim, bias=True)})
    self.action_decoders = nn.ModuleDict({"bimanual_nav": nn.Linear(dim, 16)})
    self.proprio_encoders = nn.ModuleDict({"bimanual_nav": nn.Linear(16, dim)})
    self.dit = nn.ModuleList([
        FlowBlock(dim, heads=kw["n_heads"], use_cross_attn=True, use_rope=True,
                  query_seq_len=100, rope_theta=1000.0) for _ in range(kw["n_layers"])
    ])
    self.adaln = nn.ModuleDict({"bimanual_nav": SharedAdaLNController(dim, dim, use_cross_attn=True)})
    self.t_embedder = TimestepEmbedder(dim)
    self.frequency_embedder = FreqEmbedder(dim)


def model(cls, **kwargs):
    with patch.object(FlowerBimanual, "__init__", tiny_base):
        torch.manual_seed(7321)
        return cls("test", dit_dim=32, n_heads=4, n_layers=2, **kwargs).eval()


def conditions(net, b=2):
    return {"state": torch.randn(b, 14), "context": torch.randn(b, 5, 32),
            "frequency": net.frequency_embedder(torch.full((b,), 30.0)), "gate": torch.ones(b)}


def model_checks():
    physical = model(FlowerSharedDuo, gate="open")
    closed = model(FlowerSharedDuo, gate="closed")
    closed.load_state_dict(physical.state_dict(), strict=True)
    cond = conditions(physical)
    x, t = torch.randn(2, 12, 14), torch.tensor([0.2, 0.8])
    for gate, net in ((0.0, closed), (1.0, physical)):
        opts = {**cond, "gate": torch.full((2,), gate)}
        z = x.clone().requires_grad_()
        y = net.velocity(z, t, opts)
        grad = torch.autograd.grad(y[0, 3, :7].sum(), z)[0]
        assert (grad[0, 3, 7:].abs().sum() > 1e-7).item() == bool(gate)
        assert not grad[0, 4:].any()
        opts["context"] = opts["context"] + torch.randn(2, 5, 32)
        assert (net.velocity(x, t, opts)[:, :, :7] - y[:, :, :7]).abs().sum() > 1e-5
    grouped = model(Grouped, token_groups=ARM_GROUPS)
    torch.testing.assert_close(grouped.velocity(x, t, cond), physical.velocity(x, t, cond))
    separate = model(FlowerSeparateDuo)
    z = x.clone().requires_grad_()
    y = separate.velocity(z, t, conditions(separate))
    assert not torch.autograd.grad(y[0, 3, :7].sum(), z)[0][0, :, 7:].any()
    assert all(l is not r for l, r in zip(separate.dit, separate.dit_R))

    for name, groups in {**LEGACY_GROUPS, **ACTION_GROUPS}.items():
        legacy = name in LEGACY_GROUPS
        net = model(Legacy if legacy else Grouped, token_groups=groups)
        opts = conditions(net)
        opts["state"] = torch.arange(14.0).expand(2, 14)
        state_inputs = {}
        with net.state_in_L.register_forward_pre_hook(lambda _, a: state_inputs.update(left=a[0].detach())), \
                net.state_in_R.register_forward_pre_hook(lambda _, a: state_inputs.update(right=a[0].detach())):
            actions = torch.randn(2, 50, 14)
            mask = torch.arange(50).expand(2, 50) < torch.tensor([3, 49])[:, None]
            torch.manual_seed(120)
            loss = net.flow_loss(opts, actions, mask)
        for side, indices in zip(("left", "right"), groups if legacy else ARM_GROUPS):
            expected = torch.tensor([*indices, 1.0]).expand_as(state_inputs[side])
            torch.testing.assert_close(state_inputs[side], expected)
        torch.manual_seed(120)
        time = (torch.rand(1) + torch.arange(2) / 2) % (1 - 1e-5)
        noise = torch.randn_like(actions)
        mixture = (1 - time[:, None, None]) * actions + time[:, None, None] * noise
        output = net.velocity(mixture, time, opts)
        expected = ((output - (noise - actions)).square() * mask[:, :, None]).sum() / (mask.sum() * 14)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        chunk = net.sample(opts)
        assert chunk.shape == (2, 50, 14) and chunk.isfinite().all()
        print(f"RoboTwin {name}: H50 state routing, masked loss, backward and Euler")
    for variant in ("baseline", "duo"):
        cfg = load_config(f"configs/robodojo/{variant}.json")["model"]
        cfg.update(dit_dim=32, vlm_hidden_dim=32, layers=2, heads=4, chunk=5,
                   dropout=0.0, gradient_checkpointing=False)
        head = FlowerHead(cfg).eval()
        x = torch.randn(2, 5, 14, requires_grad=True)
        y = head.velocity(x, t, torch.randn(2, 8, 32), torch.randn(2, 14),
                          context_mask=torch.ones(2, 8, dtype=torch.bool))
        assert y.shape == x.shape and y.isfinite().all()
        y.square().sum().backward()
        assert torch.isfinite(x.grad).all()
    print("Shared 7+7 gate, independent heads, RoboDojo bimanual/baseline head checks pass")


class Norm:
    def to_dict(self):
        return {"lo": [0.0] * 14}


class TwinData:
    def __init__(self, _cache, chunk):
        self.ep_list = [550 * t + j for t in range(50) for j in range(50)]
        self.episodes = {e: {"from": i, "to": i + 1} for i, e in enumerate(self.ep_list)}
        self.frames = np.arange(2500)
        self.norm_state = self.norm_action = Norm()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        return {"actions": torch.tensor([float(i % 9) / 10, 1.0]), "index": i}


class TwinPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm = nn.Linear(2, 3)
        self.head = nn.Linear(3, 2)
        self.drop = nn.Dropout(0.3)

    def forward(self, batch):
        actions = batch["actions"]
        scale = 1 + torch.rand(()) + 0.1 * random.random() + 0.1 * float(np.random.rand())
        return (self.head(self.drop(self.vlm(actions))) * scale - actions).square().mean()


class DojoData:
    def __init__(self, _manifest, chunk):
        self.chunk = chunk
        self.meta = {"video_hashes_complete": True, "fps": 25, "identity": "synthetic", "norm": {}}

    def __len__(self):
        return 17

    def verify(self, full_sources=False):
        pass

    def valid_steps(self, ids):
        return np.array([self.chunk - int(i % 5) for i in ids])

    def __getitem__(self, i):
        return {"actions": torch.full((self.chunk, 14), float(i % 9) / 10),
                "action_mask": torch.arange(self.chunk) < self.chunk - int(i % 5), "index": i}


class DojoPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm = nn.Linear(14, 3)
        self.head = nn.Linear(3, 14)
        self.drop = nn.Dropout(0.3)

    def forward(self, batch, noise, time, keep):
        actions = batch["actions"]
        prediction = self.head(self.drop(self.vlm(actions))) + time[:, None, None]
        return ((prediction - (noise - actions)).square() * batch["action_mask"][:, :, None]).sum()


def identical_state(left, right):
    assert left["step"] == right["step"] == 5
    for key in left["model"]:
        torch.testing.assert_close(left["model"][key], right["model"][key], rtol=0, atol=0)
    for key, state in left["optimizer"]["state"].items():
        for k, v in state.items():
            torch.testing.assert_close(v, right["optimizer"]["state"][key][k], rtol=0, atol=0)


def trainer_checks(root):
    cache = root / "cache"
    cache.mkdir()
    florence = root / "florence"
    florence.mkdir()
    florence_config = florence / "config.json"
    original_florence = '{"width": 32}'
    florence_config.write_text(original_florence)
    (florence / "weights.safetensors").write_bytes(b"synthetic weight bytes")
    for name in ("cache_meta.json", "episodes.json", "norm_stats.json", "frames.npz",
                 *(f"{c}.idx.npy" for c in twin.CAMERAS), *(f"{c}.bin" for c in twin.CAMERAS)):
        (cache / name).write_bytes(b"same length")
    initial = twin.cache_identity(cache)
    (cache / f"{twin.CAMERAS[0]}.bin").write_bytes(b"Same Length")
    assert twin.cache_identity(cache) != initial
    recipe = {"batch": 8, "updates": 5, "cosine_steps": 4,
              "head_lr": 0.01, "vlm_lr": 0.003, "probe_every": 2}

    def args(name, stop=None, resume=False):
        return Namespace(device="cpu", microbatch=2, stop_after=stop, workers=0, cache=cache,
                         variant="physical7", activation_checkpointing=False, florence=florence,
                         out=root / name, resume=resume, pretrained_head=root / "unused.pt")

    with patch.object(twin, "RoboTwinDataset", TwinData), patch.object(twin, "make_policy", lambda *a: TwinPolicy()):
        twin.train(args("twin_full"), recipe)
        twin.train(args("twin_resumed", 3), recipe)
        checkpoint_path = root / "twin_resumed/latest.pt"
        original_checkpoint = checkpoint_path.read_bytes()

        def require_mismatch():
            try:
                twin.train(args("twin_resumed", resume=True), recipe)
            except ValueError as error:
                assert "Resume checkpoint differs" in str(error), error
                assert checkpoint_path.read_bytes() == original_checkpoint
            else:
                raise AssertionError("Changed source or model inputs accepted by resume")

        florence_config.write_text('{"width": 64}')
        require_mismatch()
        florence_config.write_text(original_florence)
        alternate_source = root / "code-change" / "duo_robotwin" / "train.py"
        alternate_source.parent.mkdir(parents=True)
        alternate_source.write_text("# A synthetic changed source fingerprint\n")
        with patch.object(twin, "__file__", str(alternate_source)):
            require_mismatch()
        print("RoboTwin rejects changed Florence contents and source signatures without changing checkpoint")
        twin.train(args("twin_resumed", resume=True), recipe)
    a, b = [torch.load(root / name / "latest.pt", map_location="cpu", weights_only=False)
            for name in ("twin_full", "twin_resumed")]
    identical_state(a, b)
    assert a["best"] == b["best"] and a["ranks"][0]["cursor"] == b["ranks"][0]["cursor"]
    assert torch.equal(a["ranks"][0]["rng"]["cpu"], b["ranks"][0]["rng"]["cpu"])
    assert a["ranks"][0]["rng"]["python"] == b["ranks"][0]["rng"]["python"]
    net = TwinPolicy().train()
    net.vlm.eval()
    rng = torch.get_rng_state().clone()
    assert np.isfinite(twin.probe_loss(net, [{"actions": torch.ones(2, 2)}], torch.device("cpu")))
    assert net.training and not net.vlm.training and torch.equal(rng, torch.get_rng_state())

    def initialize(cfg):
        torch.manual_seed(cfg["train"]["seed"])
        return DojoPolicy(), {"initialization": "synthetic"}

    cfg = load_config("configs/robodojo/duo.json")
    cfg["data"] = {"manifest": "unused"}
    cfg["model"]["chunk"] = 5
    cfg["train"].update(global_batch=8, updates=5, workers=0, save_every=2, keep_every=2)
    plan = batch_plan(8, 1, 2)
    with patch.object(dojo, "RoboDojoDataset", DojoData), patch.object(dojo, "initialize", initialize), \
            patch.object(dojo, "initial_sources", lambda _: {"source": "synthetic"}):
        dojo.run(cfg, plan, root / "dojo_full", device_type="cpu")
        dojo.run(cfg, plan, root / "dojo_resumed", stop_after=3, device_type="cpu")
        dojo.run(cfg, plan, root / "dojo_resumed", resume=True, device_type="cpu")
    full, resumed = [torch.load(root / name / "checkpoints/latest.pt", map_location="cpu", weights_only=False)
                     for name in ("dojo_full", "dojo_resumed")]
    identical_state(full, resumed)
    assert resumed["complete"]
    for s in (2, 4):
        retained = root / "dojo_resumed" / "checkpoints" / f"step_{s:06d}.pt"
        assert torch.load(retained, map_location="cpu", weights_only=False)["step"] == s
    print("Both training loops: uninterrupted 5 == 3 + resume 2, exact CPU parameter and AdamW comparisons")


def create_video(path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as video:
        stream = video.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 24
        stream.pix_fmt = "yuv420p"
        for color in (30, 50, 70):
            frame = av.VideoFrame.from_ndarray(np.full((24, 24, 3), color, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


def data_checks(root):
    cameras = twin.CAMERAS
    state = np.arange(42, dtype=np.float32).reshape(3, 14) / 100
    images = np.full((3, 224, 224, 3), 80, dtype=np.uint8)
    np.savez(root / "twin_episode.npz", state=state, action=state + 0.1, **dict.fromkeys(cameras, images))
    inv = root / "twin_inventory.jsonl"
    inv.write_text(json.dumps({"task_index": 0, "episode": 0, "instruction": "Move.", "npz": "twin_episode.npz"}))
    pack(inv, root / "twin_prepared", tasks=1, per_task=1)
    sample = RoboTwinDataset(root / "twin_prepared", chunk=4)[1]
    assert sample["actions"].shape == (4, 14) and sample["action_mask"].tolist() == [True, True, False, False]
    assert all(sample[k].shape == (3, 224, 224) for k in ("rgb_static", "rgb_gripper", "rgb_third"))

    source = root / "dojo_source"
    (source / "meta").mkdir(parents=True)
    (source / "data").mkdir()
    paths = ("data/episode_{episode_index:06d}.parquet", "videos/{video_key}/episode_{episode_index:06d}.mp4")
    features = {"observation.images." + c: {"dtype": "video"} for c in cameras}
    info = {"codebase_version": "v2.1", "total_episodes": 1, "total_tasks": 1, "total_frames": 3,
            "fps": 25, "data_path": paths[0], "video_path": paths[1], "chunks_size": 1000, "features": features}
    (source / "meta/info.json").write_text(json.dumps(info))
    (source / "meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 3}))
    (source / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "Move."}))
    valid_action = np.concatenate([state[1:], state[-1:] + 0.2], axis=0)
    pq.write_table(pa.table({"observation.state": state.tolist(), "action": valid_action.tolist(),
                             "timestamp": [0.0, 0.04, 0.08], "task_index": [0] * 3,
                             "episode_index": [0] * 3, "frame_index": list(range(3))}),
                   source / paths[0].format(episode_index=0))
    for camera in cameras:
        create_video(source / paths[1].format(video_key="observation.images." + camera, episode_index=0), 25)
    manifest = prepare(source, root / "dojo_prepared", expected_episodes=1, expected_tasks=1)
    assert manifest["total_frames"] == 3 and manifest["video_hashes_complete"]
    with RoboDojoDataset(root / "dojo_prepared/manifest.json", chunk=4) as dataset:
        dataset.verify(full_sources=True)
        np.testing.assert_array_equal(dataset.action[-1], valid_action[-1])
        sample = dataset[1]
        assert sample["action_mask"].tolist() == [True, True, False, False]
        assert all(sample[k].shape == (3, 224, 224) for k in ("rgb_static", "rgb_gripper", "rgb_third"))
    print("Both packers: synthetic aligned three-camera episodes, cache/load/masks, PyAV and Parquet decode")


if __name__ == "__main__":
    model_checks()
    with tempfile.TemporaryDirectory(prefix="duo-independent-checks-") as directory:
        scratch = Path(directory)
        trainer_checks(scratch)
        data_checks(scratch)

