import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.smolvla import SmolVLAPolicy
from lerobot_policy_smolvla_duo.training100k import Baseline100kSchedulerConfig
from duo_robotwin.config import recipe
from duo_robotwin.evaluation import lerobot_policy as deploy_policy


class NativeSmolVLA(unittest.TestCase):
    def test_baseline_phase_configs_and_checkpoint_dispatch(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "train_config.json"
        path.write_text(json.dumps(recipe("smolvla.baseline")))
        initial = TrainPipelineConfig.from_pretrained(path)
        resumed = TrainPipelineConfig.from_pretrained(path, cli_args=[
            "--steps=100000", "--resume=true", "--policy.load_vlm_weights=false",
        ])
        self.assertIsInstance(initial.scheduler, Baseline100kSchedulerConfig)
        self.assertEqual(initial.dataset.episodes, recipe("smolvla.duo")["dataset"]["episodes"])
        self.assertEqual(initial.batch_size * 4, 32)
        self.assertEqual((initial.steps, resumed.steps), (15000, 100000))
        self.assertTrue(initial.policy.load_vlm_weights)
        self.assertFalse(resumed.policy.load_vlm_weights)
        param = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.AdamW([param], lr=initial.optimizer.lr)
        self.assertEqual(initial.scheduler.build(opt, initial.steps).lr_lambdas[0](15000),
                         resumed.scheduler.build(opt, resumed.steps).lr_lambdas[0](15000))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            resumed.policy.save_pretrained(path)
            with patch.object(SmolVLAPolicy, "from_pretrained", return_value=torch.nn.Identity()) as load, \
                 patch.object(deploy_policy, "make_pre_post_processors", return_value=(None, None)):
                session = deploy_policy.get_model(dict(checkpoint=tmp, device="cpu", family="smolvla", tokenizer=tmp))
            self.assertEqual(session["device"], torch.device("cpu"))
            self.assertEqual(load.call_args.kwargs["config"].type, "smolvla")
            self.assertTrue(load.call_args.kwargs["strict"])
