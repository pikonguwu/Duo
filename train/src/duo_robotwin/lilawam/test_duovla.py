"""CPU checks: initialization, causal cross-arm influence, losses and inference.

Run: python -m unittest test_duovla -v
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from models.model_runner import ModelFactory, VLAWrapper
from models.vla_duovla import DuoVLAModel
from models.vla_model_fm import VLAModel, calc_flow_matching_loss, get_1d_sincos_pos_embed


ROOT = Path(__file__).resolve().parent


def tiny_config():
    cfg = OmegaConf.load(ROOT / 'configs/duo.yaml')
    cfg.model.action_expert.update(depth=3, hidden_size=32, num_heads=4,
                                   vlm_adapter_num_queries=4, adapter_depth=1)
    cfg.model.future_feat.num_decoder_layers = 1
    cfg.model.vision_encoder.feat_layers = [-3, -2, -1]
    cfg.dataset.image_size = [32, 32]
    return cfg


def create_model(cfg):
    return ModelFactory.create_action_model(cfg, 16, 3, task_cond_dim=16)


class FakeVision(nn.Module):
    def forward(self, pixel_values, **kwargs):
        batch = pixel_values.shape[0]
        values = torch.arange(9 * 16, device=pixel_values.device, dtype=pixel_values.dtype)
        values = values.reshape(1, 9, 16).expand(batch, -1, -1) / 144
        return SimpleNamespace(hidden_states=tuple(values + i / 10 for i in range(4)))


class DuoVLATest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(42)
        self.cfg = tiny_config()

    def inputs(self):
        return dict(t=torch.full((2,), 0.5), noisy_actions=torch.randn(2, 32, 14),
                    qpos_history=torch.randn(2, 1, 16),
                    dino_features_list=[torch.randn(2, 9, 16) for _ in range(3)],
                    task_cond=torch.randn(2, 16))

    def test_baseline_and_config_parity(self):
        baseline = OmegaConf.load(ROOT / 'configs/baseline.yaml')
        duo = OmegaConf.load(ROOT / 'configs/duo.yaml')
        self.assertEqual(duo.model.pop('variant'), 'duovla')
        self.assertEqual(baseline, duo)
        self.assertEqual(baseline.training.batch_size * 4 * baseline.training.grad_accum_steps, 1024)
        del self.cfg.model.variant
        torch.manual_seed(0)
        implicit = create_model(self.cfg)
        self.cfg.model.variant = 'baseline'
        torch.manual_seed(0)
        explicit = create_model(self.cfg)
        self.assertIs(type(implicit), VLAModel)
        for name, value in implicit.state_dict().items():
            self.assertTrue(torch.equal(value, explicit.state_dict()[name]), name)
        self.cfg.model.variant = 'typo'
        with self.assertRaises(ValueError):
            create_model(self.cfg)

    def test_shared_weights_initialization_and_strict_checkpoints(self):
        self.cfg.model.variant = 'baseline'
        torch.manual_seed(0)
        baseline = create_model(self.cfg)
        rng = torch.get_rng_state()
        self.cfg.model.variant = 'duovla'
        torch.manual_seed(0)
        duo = create_model(self.cfg)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertIs(type(duo), DuoVLAModel)
        self.assertEqual(len(duo.blocks), 3)
        for name, value in duo.state_dict().items():
            if name in baseline.state_dict() and name != 'action_pos_emb':
                self.assertTrue(torch.equal(value, baseline.state_dict()[name]), name)
        for arm in ('L', 'R'):
            section = slice(0, 7) if arm == 'L' else slice(7, 14)
            self.assertTrue(torch.equal(getattr(duo, f'action_in_{arm}').weight,
                                        baseline.action_proj.weight[:, section]))
            self.assertTrue(torch.equal(getattr(duo, f'action_out_{arm}').weight,
                                        baseline.output_proj.weight[section]))
            state = getattr(duo, f'state_in_{arm}')
            self.assertEqual(state.in_features, 9)
            self.assertEqual(torch.count_nonzero(state.weight).item(), 0)
            self.assertEqual(torch.count_nonzero(state.bias).item(), 0)
        torch.testing.assert_close(duo.action_pos_emb, get_1d_sincos_pos_embed(32, 33)[:, 1:])
        self.assertEqual(sum(p.numel() for p in duo.parameters()) -
                         sum(p.numel() for p in baseline.parameters()), 6 * 32)
        restored = create_model(self.cfg)
        restored.load_state_dict(duo.state_dict(), strict=True)
        args = self.inputs()
        torch.testing.assert_close(duo(**args)['final_pred'], restored(**args)['final_pred'])
        with self.assertRaises(RuntimeError):
            duo.load_state_dict(baseline.state_dict(), strict=True)

    def test_multilayer_causality_and_cross_arm_gradients(self):
        model = create_model(self.cfg).eval()
        # adaLN starts at zero; open its residuals to test actual multilayer attention paths.
        with torch.no_grad():
            for block in model.blocks:
                nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.05)
            for state in (model.state_in_L, model.state_in_R):
                nn.init.normal_(state.weight, std=0.05)
        args = self.inputs()
        args['noisy_actions'].requires_grad_()
        args['qpos_history'].requires_grad_()
        result = model(**args)
        altered = dict(args)
        altered['noisy_actions'] = args['noisy_actions'].detach().clone()
        altered['noisy_actions'][:, 16:] = torch.randn(2, 16, 14) * 10
        result_changed = model(**altered)
        torch.testing.assert_close(result['final_pred'][:, :16], result_changed['final_pred'][:, :16],
                                   atol=1e-6, rtol=0)
        torch.testing.assert_close(result['cond_tokens'], result_changed['cond_tokens'], atol=1e-6, rtol=0)
        self.assertGreater((result['final_pred'][:, 16:] - result_changed['final_pred'][:, 16:]).abs().max(), 0.01)
        for arm, other in ((slice(0, 7), slice(7, 14)), (slice(7, 14), slice(0, 7))):
            action_grad, state_grad = torch.autograd.grad(result['final_pred'][:, 15, arm].square().sum(),
                                                         (args['noisy_actions'], args['qpos_history']),
                                                         retain_graph=True)
            self.assertGreater(action_grad[:, 15, other].abs().sum(), 1e-8)
            self.assertEqual(torch.count_nonzero(action_grad[:, 16:]).item(), 0)
            self.assertGreater(state_grad[..., :8].abs().sum(), 1e-8)
            self.assertGreater(state_grad[..., 8:].abs().sum(), 1e-8)

    def test_loss_backward_all_parameters_and_bad_inputs(self):
        model = create_model(self.cfg)
        args = self.inputs()
        loss, info = calc_flow_matching_loss(
            model, x1=args['noisy_actions'], qpos_history=args['qpos_history'],
            dino_features_list=args['dino_features_list'], task_cond=args['task_cond'],
            time_sampler='logit_normal', use_future_feat=True,
            future_feat_target=torch.randn(2, 4, 16), lambda_future_feat=0.5)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(loss.item(), info['loss_mse'] + 0.5 * info['loss_future_feat'], places=5)
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        for name in ('action_in_L.weight', 'action_out_R.weight', 'stream_embed'):
            self.assertGreater(dict(model.named_parameters())[name].grad.abs().sum(), 0)
        for invalid in ({'qpos_history': torch.randn(2, 1, 14)},
                        {'noisy_actions': torch.randn(2, 31, 14)}, {'task_cond': None}):
            with self.assertRaises(ValueError):
                model(**dict(args, **invalid))
        self.cfg.common.state_dim = 14
        with self.assertRaises(ValueError):
            create_model(self.cfg)

    def test_existing_training_wrapper_and_inference(self):
        from robotwin_infer import RobotWinInference
        from train import build_train_config_from_yaml
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stats = {'robotwin2': {name: {'min': [-1.] * dim, 'max': [1.] * dim}
                                   for name, dim in [('action', 14), ('state', 16)]}}
            norm = root / 'norm.json'
            norm.write_text(json.dumps(stats))
            model = create_model(self.cfg)
            wrapper = VLAWrapper(FakeVision(), model, 'logit_normal', [-3, -2, -1],
                                 True, 4, 'cpu', torch.float32, str(norm),
                                 build_train_config_from_yaml(self.cfg), future_feat_target_layer=-1)
            batch = dict(pixel_values=torch.randn(2, 3, 32, 32), state=torch.randn(2, 1, 16),
                         action_sequence=torch.randn(2, 32, 14), task_cond=torch.randn(2, 16),
                         future_pixel_values=torch.randn(2, 3, 32, 32))
            loss, _ = wrapper(batch)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.cfg.dataset.task_cond_dir = str(root)
            (root / 'test_task').mkdir()
            np.save(root / 'test_task/task_cond.npy', np.zeros(16, dtype=np.float32))
            OmegaConf.save(self.cfg, root / 'config.yaml')
            torch.save({'model_state_dict': model.state_dict()}, root / 'checkpoint.pt')
            with patch.object(ModelFactory, 'create_vision_encoder', return_value=(FakeVision(), 16, 4, 16)):
                engine = RobotWinInference(str(root / 'config.yaml'), str(root / 'checkpoint.pt'),
                                           str(norm), device='cpu', dtype=torch.float32, task_name='test_task')
            observation = {'endpose': {'left_endpose': np.zeros(7), 'right_endpose': np.zeros(7),
                                      'left_gripper': 0., 'right_gripper': 0.},
                           'observation': {'head_camera': {'rgb': np.zeros((32, 32, 3), dtype=np.uint8)}}}
            torch.manual_seed(7)
            action = engine.step(observation)
            self.assertEqual(action.shape, (14,))
            self.assertTrue(np.isfinite(action).all())
            self.assertEqual(len(engine.action_queue), 15)
            engine.reset()
            self.assertEqual(len(engine.action_queue), 0)
            torch.manual_seed(7)
            np.testing.assert_allclose(engine.step(observation), action)


if __name__ == '__main__':
    unittest.main()
