import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from duo_robotwin.evaluation import deploy_policy
from real_robot.soft_parcel.flower_dataset import EpochBatches

ROOT = Path(__file__).resolve().parents[1]


def test_flower_rollout_scales_and_stops():
    seen = []
    def predict(batch):
        seen.append(batch)
        return torch.zeros(1, 50, 14)
    stats = {"lo": [1.] * 14, "rng": [4.] * 14, "dead": [True] + [False] * 13}
    model = dict(norm={"state": stats, "action": stats}, device=torch.device("cpu"),
                 policy=SimpleNamespace(predict=predict))
    actions = []
    env = SimpleNamespace(get_instruction=lambda: "test", take_action=actions.append, eval_success=True,
                          take_action_cnt=1, step_lim=4)
    cams = {name: {"rgb": np.full((12, 16, 3), i, np.uint8)}
            for i, name in enumerate(("head_camera", "left_camera", "right_camera"), 1)}
    deploy_policy.eval(env, model, {"observation": cams, "joint_action": {"vector": np.full(14, 5)}})
    assert len(actions) == 1
    np.testing.assert_array_equal(actions[0], [1] + [3] * 13)
    torch.testing.assert_close(seen[0]["proprio"], torch.tensor([[0.] + [1.] * 13]))
    for i, key in enumerate(("rgb_static", "rgb_gripper", "rgb_third"), 1):
        assert seen[0][key].shape == (1, 3, 224, 224) and (seen[0][key] == i).all()


def test_soft_parcel_split_and_epoch_budget():
    split = json.loads((ROOT / "real_robot/soft_parcel/split.json").read_text())["caches"]
    assert len(split) == 29
    assert all(set(v["train"]).isdisjoint(v["val"]) for v in split.values())
    assert [sum(len(v[k]) for v in split.values()) for k in ("train", "val")] == [111, 27]
    assert sum(not v["val"] for v in split.values()) == 2
    plans = [EpochBatches(19, 1, 8, 2, rank, 2) for rank in range(2)]
    emitted = [index for plan in plans for batch in plan for index, valid in batch if valid]
    assert sorted(emitted) == list(range(19))


def test_robodojo_replans_after_sixteen_actions():
    from flower_robodojo.inference import InferenceSession

    class StubPolicy(torch.nn.Linear):
        def predict(self, batch, noise):
            assert noise.shape == (1, 50, 14)
            return torch.zeros_like(noise)

    stats = {"q01": [0.0] * 14, "q99": [1.0] * 14}
    state = {f"{arm}_{joint}_joint_state": np.zeros(n, dtype=np.float32)
             for arm in ("left", "right") for joint, n in (("arm", 6), ("ee", 1))}
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    vision = {k: {"color": image} for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")}
    for variant in ("baseline", "duo"):
        cfg = json.loads((ROOT / "configs" / "robodojo" / f"{variant}.json").read_text())
        assert cfg["eval"]["actions_per_chunk"] == 16
        legacy_cfg = {key: value for key, value in cfg.items() if key != "eval"}
        for checkpoint_cfg in (cfg, legacy_cfg):
            session = InferenceSession(StubPolicy(1, 1), checkpoint_cfg,
                                       {"state": stats, "action": stats}, [6, 6], [1, 1])
            session.update([{"state": state, "vision": vision, "instruction": "Move the object."}])
            actions, = session.actions()
            assert len(actions) == 16
            np.testing.assert_allclose(actions[0]["left_arm_joint_state"], np.full(6, 0.5))
