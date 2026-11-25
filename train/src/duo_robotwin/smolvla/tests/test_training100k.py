import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from lerobot.configs import PreTrainedConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot_policy_smolvla_duo.configuration_smolvla_duo import SmolVLADuoConfig
from lerobot_policy_smolvla_duo.modeling_smolvla_duo import SmolVLADuoPolicy
from lerobot_policy_smolvla_duo.training100k import (
    Baseline100kSchedulerConfig, apply_precision_phase, transition_after15000,
)
from test_flower_contract import small_init


def precision_init(self, config=None, **kwargs):
    small_init(self, config=config, **kwargs)
    vlm=self.model.vlm_with_expert.vlm
    vlm.model.vision_model=nn.Linear(2,3,dtype=torch.bfloat16)
    vlm.model.connector=nn.Linear(3,2,dtype=torch.bfloat16)
    vlm.lm_head=nn.Linear(2,2,bias=False,dtype=torch.bfloat16).requires_grad_(False)
    apply_precision_phase(self,self.config.duo_precision_phase)


def policy():
    p=SmolVLADuoPolicy.__new__(SmolVLADuoPolicy);precision_init(p);return p


class Training100k(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_lr_matches_both_real_baseline_schedulers_at_all_updates(self):
        cfg=Baseline100kSchedulerConfig()
        param=nn.Parameter(torch.ones(1));opt=torch.optim.AdamW([param],lr=1e-4)
        original=CosineDecayWithWarmupSchedulerConfig(1000,20000,1e-4,2.5e-6).build(opt,20000)
        from smolvla_resume_schedule import SmolVLAResumeCosineConfig
        continuation=SmolVLAResumeCosineConfig().build(opt,100000)
        for step in range(100001):
            expected=(original if step<=15000 else continuation).lr_lambdas[0](step)*1e-4
            self.assertAlmostEqual(cfg.lr_at(step),expected,delta=2e-20)
        self.assertEqual(cfg.lr_at(100000),2.5e-6)

    def test_loading_original15k_scheduler_preserves_lr_then_continues(self):
        cfg=Baseline100kSchedulerConfig();param=nn.Parameter(torch.ones(1))
        opt=torch.optim.AdamW([param],lr=1e-4);scheduler=cfg.build(opt,100000)
        saved=json.loads(Path(__file__).with_name('scheduler_15000.json').read_text())
        scheduler.load_state_dict(saved);opt.param_groups[0]['lr']=saved['_last_lr'][0]
        self.assertEqual(scheduler.last_epoch,15000)
        self.assertEqual(opt.param_groups[0]['lr'],cfg.anchor_lr)
        opt.step();scheduler.step()
        self.assertEqual(scheduler.last_epoch,15001)
        self.assertAlmostEqual(opt.param_groups[0]['lr'],cfg.lr_at(15001),delta=2e-20)
        with self.assertRaises(ValueError):cfg.build(opt,20000)

    def test_precision_and_adamw_match_baseline_load_state_cast(self):
        p=policy();opt=torch.optim.AdamW(p.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=1e-10)
        for v in p.parameters():
            if v.requires_grad:v.grad=torch.full_like(v,.125)
        opt.step();opt.zero_grad(set_to_none=True)
        weights=copy.deepcopy(p.state_dict());state=copy.deepcopy(opt.state_dict())
        expected=policy();apply_precision_phase(expected,'after15000');expected.load_state_dict(weights)
        expected_opt=torch.optim.AdamW(expected.parameters(),lr=1e-4,betas=(.9,.95),weight_decay=1e-10)
        expected_opt.load_state_dict(state)
        ids=[id(v) for v in p.parameters()];rng=torch.get_rng_state().clone()
        receipt=transition_after15000(p,opt,15000)
        self.assertFalse(receipt['optimizer_reset']);self.assertTrue(receipt['DDP_rebuild_required'])
        self.assertEqual(ids,[id(v) for v in p.parameters()]);torch.testing.assert_close(rng,torch.get_rng_state(),rtol=0,atol=0)
        for (n,v),(nn_,vv) in zip(p.named_parameters(),expected.named_parameters()):
            self.assertEqual(n,nn_);self.assertEqual(v.dtype,vv.dtype)
            torch.testing.assert_close(v,vv,rtol=0,atol=0)
            for key,value in opt.state.get(v,{}).items():
                torch.testing.assert_close(value,expected_opt.state[vv][key],rtol=0,atol=0)
            if v.requires_grad:v.grad=torch.full_like(v,.0625);vv.grad=torch.full_like(vv,.0625)
        opt.step();expected_opt.step()
        for x,y in zip(p.parameters(),expected.parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
        opt.zero_grad(set_to_none=True)
        with self.assertRaises(ValueError):transition_after15000(p,opt,15000)

    def test_phase2_checkpoint_roundtrip_and_optimizer_restore(self):
        p=policy();opt=torch.optim.AdamW(p.parameters(),lr=1e-4)
        for v in p.parameters():
            if v.requires_grad:v.grad=torch.ones_like(v)
        opt.step();opt.zero_grad(set_to_none=True);transition_after15000(p,opt,15000)
        with tempfile.TemporaryDirectory() as d:
            p.save_pretrained(d);torch.save(opt.state_dict(),Path(d)/'optimizer.pt')
            cfg=PreTrainedConfig.from_pretrained(d,local_files_only=True)
            self.assertEqual(cfg.duo_precision_phase,'after15000')
            with patch.object(SmolVLADuoPolicy,'__init__',precision_init):
                restored=SmolVLADuoPolicy.from_pretrained(d,config=cfg)
            for k,v in p.state_dict().items():
                self.assertEqual(v.dtype,restored.state_dict()[k].dtype)
                torch.testing.assert_close(v,restored.state_dict()[k],rtol=0,atol=0)
            restored_opt=torch.optim.AdamW(restored.parameters(),lr=1e-4)
            restored_opt.load_state_dict(torch.load(Path(d)/'optimizer.pt',weights_only=True))
            for x,y in zip(p.parameters(),restored.parameters()):
                for key,value in opt.state.get(x,{}).items():torch.testing.assert_close(value,restored_opt.state[y][key],rtol=0,atol=0)

    def test_original_initializer_cannot_skip_first_phase(self):
        cfg=SmolVLADuoConfig(device='cpu',duo_precision_phase='after15000')
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'config.json').write_text(json.dumps({'type':'smolvla'}))
            with self.assertRaisesRegex(ValueError,'Original SmolVLA initialization'):
                SmolVLADuoPolicy.from_pretrained(d,config=cfg)


if __name__=='__main__':unittest.main(verbosity=2)
