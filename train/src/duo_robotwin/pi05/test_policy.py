"""Offline checks for the pi0.5 transfer and the RoboTwin LeRobot interface."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from lerobot.types import TransitionKey
from lerobot.utils.constants import OBS_STATE

from safetensors.torch import save_file

from comparison import DuoPI05Pytorch, DuoProcessor, configure_preprocessor
from strict_policy import load_policy
from duo_robotwin.evaluation import lerobot_policy as deploy_policy


class TransferTests(unittest.TestCase):
    def test_native_baseline_weights_and_processor(self):
        policy = nn.Module()
        policy.model = nn.Linear(2, 1)
        policy._fix_pytorch_state_dict_keys = lambda state, config: state
        with TemporaryDirectory() as tmp, patch("strict_policy.PI05Policy", return_value=policy):
            path = Path(tmp) / "model.safetensors"
            state = {"weight": torch.ones(1, 2), "bias": torch.zeros(1)}
            save_file(state, path)
            actual = load_policy(tmp, SimpleNamespace(), variant="baseline")
            torch.testing.assert_close(actual.model.weight, state["weight"])
            save_file({"weight": state["weight"]}, path)
            with self.assertRaises(RuntimeError):
                load_policy(tmp, SimpleNamespace(), variant="baseline")
        processor = SimpleNamespace(steps=[object()])
        original = list(processor.steps)
        with patch.dict(os.environ, COMPARISON_VARIANT="baseline"):
            configure_preprocessor(processor, seed=42)
        self.assertEqual(processor.steps, original)

    def test_two_arm_attention(self):
        mask = DuoPI05Pytorch.suffix_block_mask(SimpleNamespace(ctok=False), torch.tensor([0., 1.]), 50)
        self.assertEqual(tuple(mask.shape), (2, 102, 102))
        self.assertTrue(mask[0, :51, :51].all() and mask[0, 51:, 51:].all())
        self.assertFalse(mask[0, :51, 51:].any() or mask[0, 51:, :51].any())
        self.assertTrue(mask[1].all())

    def test_output_order(self):
        eye = nn.Linear(7, 7, bias=False)
        with torch.no_grad():
            eye.weight.copy_(torch.eye(7))
        model = SimpleNamespace(config=SimpleNamespace(chunk_size=3), action_out_L=eye, action_out_R=eye)
        hidden = torch.arange(56).float().view(1, 8, 7)
        actions = DuoPI05Pytorch.split_out(model, hidden)
        torch.testing.assert_close(actions[..., :7], hidden[:, 1:4])
        torch.testing.assert_close(actions[..., 7:], hidden[:, 5:8])

    def test_training_gate_and_padding(self):
        processor = DuoProcessor("duo")
        processor._training = True
        state = torch.arange(28).view(2, 14).float()
        pad = torch.zeros(2, 50, dtype=torch.bool)
        pad[0, -1] = True
        with patch.dict(os.environ, {"DUO_TRAIN_GATE": "1"}):
            result = processor({TransitionKey.OBSERVATION: {OBS_STATE: state},
                                TransitionKey.ACTION: torch.zeros(2, 50, 14),
                                TransitionKey.COMPLEMENTARY_DATA: {"task": ["task_a", "task_b"], "action_is_pad": pad}})
        extra = result[TransitionKey.COMPLEMENTARY_DATA]
        torch.testing.assert_close(extra["duo_gate"], torch.ones(2))
        torch.testing.assert_close(extra["duo_state"], state)
        torch.testing.assert_close(extra["duo_valid"], ~pad)
        self.assertTrue((extra["loss_w"][0, -1] == 0).all())

    def test_robotwin_rollout(self):
        received = []
        def predict(batch):
            received.append(batch)
            return torch.ones(1, 50, 14)
        actions = []
        env = SimpleNamespace(get_instruction=lambda: "move", take_action=actions.append,
                              eval_success=True, take_action_cnt=0, step_lim=20)
        model = dict(policy=SimpleNamespace(predict_action_chunk=predict), pre=lambda x:x,
                     post=lambda x:x, device=torch.device("cpu"))
        observation = {key: {"rgb": np.full((2, 4, 3), i * 51, np.uint8)}
                       for i, key in enumerate(["head_camera", "left_camera", "right_camera"], 1)}
        deploy_policy.eval(env, model, {"joint_action": {"vector": np.arange(14)}, "observation": observation})
        self.assertEqual(len(actions), 1)
        for i, key in enumerate(("cam_high", "cam_left_wrist", "cam_right_wrist"), 1):
            image = received[0]["observation.images." + key]
            torch.testing.assert_close(image, torch.full((1, 3, 2, 4), i * 0.2))


if __name__ == "__main__":
    unittest.main()
