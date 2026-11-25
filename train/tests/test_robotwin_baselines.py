import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from duo_robotwin.config import recipe, run_native
from duo_robotwin.interact import deploy_policy
from duo_robotwin.interact.model import InterACT, loss_fn

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_success_counts():
    with (ROOT / "src/duo_robotwin/results/robotwin.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    policies = {row["policy"] for row in rows}
    assert {"SmolVLA", "LiLa-WAM", "InterACT", "pi0.5"} <= policies
    for policy in policies:
        assert {r["setting"] for r in rows if r["policy"] == policy} == set(recipe("protocol")["settings"])
    for row in rows:
        assert int(row["valid_episodes"]) == 5000
        assert 100 * int(row["successes"]) / 5000 == pytest.approx(float(row["success_percent"]))


def test_native_recipe_and_checkpoint_override(monkeypatch):
    episodes = [t * 550 + ep for t in range(50) for ep in range(50)]
    for section in ("pi05.baseline", "pi05.duo", "smolvla.baseline", "smolvla.duo"):
        assert recipe(section)["dataset"]["episodes"] == episodes
    base = recipe("lilawam.baseline")
    duo = recipe("lilawam.duo")
    assert duo["model"].pop("variant") == "duovla" and duo == base

    def parse_native():
        return json.loads(Path(sys.argv[1].split("=", 1)[1]).read_text())

    monkeypatch.setattr(sys, "argv", ["train.py", "--batch_size=2"])
    assert run_native(parse_native, "smolvla.baseline") == recipe("smolvla.baseline")
    assert sys.argv == ["train.py", "--batch_size=2"]
    sys.argv.extend(["--config_path=checkpoint/train_config.json", "--resume=true"])
    assert run_native(lambda: list(sys.argv[1:]), "smolvla.baseline") == sys.argv[1:]


def test_interact_model_and_rollout():
    torch.set_num_threads(2)
    model = InterACT()
    images = [torch.zeros(1, 3, 32, 32, dtype=torch.uint8)] * 3
    state = torch.zeros(1, 14)
    actions = torch.zeros(1, 50, 14)
    mask = torch.arange(50)[None] < 12
    pred, mu, logvar = model(images, state, torch.tensor([0]), actions, mask)
    loss, l1, _ = loss_fn(pred, actions, mask, mu, logvar)
    torch.testing.assert_close(l1, pred[:, :12].abs().mean())
    loss.backward()
    assert all(torch.isfinite(head.weight.grad).all() for head in model.action_out)

    norm = {"lo": [-1.] * 14, "rng": [2.] * 14, "dead": [False] * 14}
    with patch.object(torch, "load", return_value={"model": model.state_dict(), "norm": {"state": norm, "action": norm}}):
        session = deploy_policy.get_model({"device": "cpu", "checkpoint": "best.pt", "task_name": "open_laptop"})
    assert session["policy"].task_id.item() == recipe("protocol")["tasks"].index("open_laptop")
    taken = []
    env = SimpleNamespace(take_action=taken.append, eval_success=True, take_action_cnt=1, step_lim=500,
                          get_instruction=lambda: "Open the laptop.")
    cams = {name: {"rgb": np.zeros((16, 16, 3), np.uint8)} for name in ("head_camera", "left_camera", "right_camera")}
    deploy_policy.eval(env, session, {"observation": cams, "joint_action": {"vector": np.zeros(14)}})
    assert len(taken) == 1 and taken[0].shape == (14,) and np.all(np.abs(taken[0]) <= 1)
