"""CPU checks against the frozen Flower mask and the real pinned SmolVLA backend."""
import ast
import copy
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from safetensors.torch import save_file
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.utils.constants import ACTION, OBS_STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
from lerobot_policy_smolvla_duo.configuration_smolvla_duo import SmolVLADuoConfig
from lerobot_policy_smolvla_duo.modeling_smolvla_duo import (
    SmolVLADuoPolicy, DUO_MODULES, suffix_block_mask, suffix_positions,
)
from fixtures import tiny_core, fixtures


def small_init(self, config=None, **kwargs):
    nn.Module.__init__(self)
    self.model = tiny_core()
    self.config = config or self.model.config
    self.config.input_features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (14,))}
    self.config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (14,))}
    self.model.config = self.config
    self.reset()


def small_policy():
    p = SmolVLADuoPolicy.__new__(SmolVLADuoPolicy)
    small_init(p)
    return p


class FlowerContract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.core = tiny_core()
        self.args = fixtures()

    def test_exact_frozen_flower_mask(self):
        path = Path(__file__).resolve().parents[2] / 'shared.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowerSharedDuo')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'attention_mask')
        scope = {'torch': torch}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
        for h in (1, 3, 50):
            gate = torch.tensor([0., 1.])
            self.assertTrue(torch.equal(suffix_block_mask(gate, h), ~scope['attention_mask'](None, gate, h, 'cpu')))

    def test_state_and_temporal_visibility_truth_table(self):
        h = 3; size = h + 1
        mask = suffix_block_mask(torch.ones(1), h)[0]
        for qa in (0, 1):
            for ka in (0, 1):
                for qt in range(size):
                    for kt in range(size):
                        self.assertEqual(bool(mask[qa*size+qt, ka*size+kt]), kt <= qt)
        self.assertTrue(mask[0, size] and mask[size, 0])
        self.assertFalse(mask[[0, size]][:, [1, 2, 3, 5, 6, 7]].any())

    def test_repeated_positions_with_padding(self):
        _, pad, _, _, _, _ = self.args
        positions = suffix_positions(pad, 3)
        torch.testing.assert_close(positions[0], torch.tensor([3, 4, 5, 6, 3, 4, 5, 6]))
        torch.testing.assert_close(positions[1], torch.tensor([5, 6, 7, 8, 5, 6, 7, 8]))

    def test_temporal_gradients_and_perturbations_both_arms(self):
        p, m, a, x, t, s = self.args
        x.requires_grad_()
        g = torch.ones(2)
        y = self.core.velocity_full(p, m, a, x, t, s, g)
        for query_arm in (0, 1):
            for query_t in range(3):
                grad = torch.autograd.grad(y[:, query_t, query_arm*7:(query_arm+1)*7].sum(), x, retain_graph=True)[0]
                for key_arm in (0, 1):
                    for key_t in range(3):
                        value = grad[:, key_t, key_arm*7:(key_arm+1)*7].abs().sum()
                        if key_t > query_t:
                            self.assertEqual(float(value), 0.)
                            changed = x.detach().clone(); changed[:, key_t, key_arm*7:(key_arm+1)*7] += 9
                            z = self.core.velocity_full(p, m, a, changed, t, s, g)
                            torch.testing.assert_close(y[:, query_t, query_arm*7:(query_arm+1)*7],
                                                       z[:, query_t, query_arm*7:(query_arm+1)*7], rtol=0, atol=0)
                        else:
                            self.assertGreater(float(value), 1e-8)

    def test_nonzero_states_reach_both_arms_without_global_shortcut(self):
        for side in ('L', 'R'):
            nn.init.normal_(getattr(self.core, 'state_in_' + side).weight, std=.2)
        p, m, a, x, t, s = self.args; s.requires_grad_()
        y = self.core.velocity_full(p, m, a, x, t, s, torch.ones(2))
        for qa in (0, 1):
            grad = torch.autograd.grad(y[..., qa*7:(qa+1)*7].sum(), s, retain_graph=True)[0]
            for ka in (0, 1):
                self.assertGreater(float(grad[:, ka*7:(ka+1)*7].abs().sum()), 1e-8)
                ss=s.detach().clone(); ss[:, ka*7:(ka+1)*7] += 7
                z=self.core.velocity_full(p,m,a,x,t,ss,torch.ones(2))
                self.assertGreater(float((y[...,qa*7:(qa+1)*7]-z[...,qa*7:(qa+1)*7]).abs().sum()), 1e-8)
        tokens=torch.randint(0,40,(2,5)); masks=torch.ones_like(tokens).bool()
        nn.init.normal_(self.core.state_proj.weight)
        pre1=self.core.embed_prefix([],[],tokens,masks,s)[0]
        pre2=self.core.embed_prefix([],[],tokens,masks,s.detach()+99)[0]
        torch.testing.assert_close(pre1,pre2,rtol=0,atol=0)
        self.assertEqual(pre1.shape[1],5)
        self.assertFalse(self.core.state_proj.weight.requires_grad)

    def test_prefix_cannot_relay_suffix_states_or_actions(self):
        p,m,a,x,t,s=self.args; x.requires_grad_(); s.requires_grad_()
        for side in ('L','R'):nn.init.normal_(getattr(self.core,'state_in_'+side).weight,std=.2)
        captured=[]; seen_masks=[]; original=self.core.vlm_with_expert.forward
        original_attention=self.core.vlm_with_expert.eager_attention_forward
        def attention(mask,*args,**kwargs):
            seen_masks.append(mask)
            return original_attention(mask,*args,**kwargs)
        def forward(*args,**kwargs):
            result=original(*args,**kwargs); captured.append(result[0][0]); return result
        with patch.object(self.core.vlm_with_expert,'forward',side_effect=forward), \
             patch.object(self.core.vlm_with_expert,'eager_attention_forward',side_effect=attention):
            self.core.velocity_full(p,m,a,x,t,s,torch.ones(2))
            self.core.velocity_full(p,m,a,x+100,t,s+100,torch.ones(2))
        # Eager attention gives fully masked padding QUERY rows undefined
        # intermediate values. They are excluded as KEYS at every layer and
        # cannot relay to a valid prefix or suffix token. Check the semantic
        # prefix here, and independently check all output temporal gradients.
        torch.testing.assert_close(captured[0][m],captured[1][m],rtol=0,atol=0)
        for mask in seen_masks:
            for i in range(len(m)):
                self.assertFalse(mask[i, :, :m.shape[1]][:, ~m[i]].any())
        dx,ds=torch.autograd.grad(captured[0][m].sum(),(x,s),allow_unused=True)
        for g in (dx,ds):self.assertTrue(g is None or not g.any())

    def test_cached_full_parity_and_immutable_prefix(self):
        p,m,a,x,t,s=self.args; gate=torch.ones(2)
        for side in ('L','R'):nn.init.normal_(getattr(self.core,'state_in_'+side).weight,std=.2)
        cache=self.core.cache_prefix(p,m,a)
        before={k:{n:v.clone() for n,v in row.items()} for k,row in cache.items()}
        full=self.core.velocity_full(p,m,a,x,t,s,gate)
        cached=self.core.velocity_cached(m,cache,x,t,s,gate)
        torch.testing.assert_close(full,cached,rtol=2e-5,atol=2e-6)
        self.core.velocity_cached(m,cache,x+9,t,s-7,gate)
        for k,row in before.items():
            for n,v in row.items():torch.testing.assert_close(v,cache[k][n],rtol=0,atol=0)

    def test_initialization_slices_bias_dtype_and_gradient_coverage(self):
        c=self.core
        for side,start in (('L',0),('R',7)):
            pin,pout=getattr(c,'action_in_'+side),getattr(c,'action_out_'+side)
            for x,y in [(pin.weight,c.action_in_proj.weight[:,start:start+7]),(pin.bias,c.action_in_proj.bias),
                        (pout.weight,c.action_out_proj.weight[start:start+7]),(pout.bias,c.action_out_proj.bias[start:start+7])]:
                torch.testing.assert_close(x,y,rtol=0,atol=0); self.assertEqual(x.dtype,y.dtype)
            self.assertFalse(getattr(c,'state_in_'+side).weight.any())
            self.assertFalse(getattr(c,'state_in_'+side).bias.any())
        p,m,a,x,t,s=self.args
        c.velocity_full(p,m,a,x,t,s,torch.ones(2)).square().mean().backward()
        for n in DUO_MODULES:
            mod=getattr(c,n);params=[mod] if isinstance(mod,nn.Parameter) else mod.parameters()
            for v in params:
                self.assertTrue(v.requires_grad);self.assertIsNotNone(v.grad);self.assertTrue(torch.isfinite(v.grad).all())
        self.assertTrue(any(v.grad is not None for v in c.vlm_with_expert.lm_expert.parameters()))
        for mod in (c.state_proj,c.action_in_proj,c.action_out_proj):self.assertFalse(any(v.requires_grad for v in mod.parameters()))

    def test_action_reassembly_time_and_arm_order(self):
        c=self.core; suffix=torch.zeros(1,8,24)
        with torch.no_grad():
            for mod in (c.action_out_L,c.action_out_R):
                mod.weight.zero_();mod.bias.zero_();mod.weight[:,:7].copy_(torch.eye(7))
        for t in range(3):suffix[:,1+t,:7]=10+t;suffix[:,5+t,:7]=20+t
        y=c.split_out(suffix)
        for t in range(3):
            torch.testing.assert_close(y[:,t,:7],torch.full((1,7),float(10+t)))
            torch.testing.assert_close(y[:,t,7:],torch.full((1,7),float(20+t)))

    def test_flow_direction_and_sampling_cache_equivalence(self):
        c=self.core; tokens=torch.randint(0,40,(2,5));m=torch.ones_like(tokens).bool()
        actions=torch.randn(2,3,14);noise=torch.randn(2,3,32);s=torch.randn(2,14);t=torch.tensor([.25,.75]);g=torch.ones(2)
        loss=c.forward_duo([],[],tokens,m,s,actions,g,noise,t)
        p,pad,att=c.embed_prefix([],[],tokens,m)
        v=c.velocity_full(p,pad,att,t[:,None,None]*noise[...,:14]+(1-t[:,None,None])*actions,t,s,g)
        torch.testing.assert_close(loss,(v-(noise[...,:14]-actions)).square())
        y=c.sample_actions_duo([],[],tokens,m,s,g,noise);c.config.use_cache=False
        z=c.sample_actions_duo([],[],tokens,m,s,g,noise)
        torch.testing.assert_close(y,z,rtol=2e-5,atol=2e-6)
        with patch.object(c,'velocity_full',return_value=noise[...,:14]-actions):
            z=c.sample_actions_duo([],[],tokens,m,s,g,noise)
        torch.testing.assert_close(z,actions,rtol=2e-5,atol=2e-6)

    def test_loss_padding_and_constant_gate(self):
        p=small_policy();b={OBS_STATE:torch.randn(2,1,14),ACTION:torch.randn(2,3,14),
          OBS_LANGUAGE_TOKENS:torch.randint(0,40,(2,5)),OBS_LANGUAGE_ATTENTION_MASK:torch.ones(2,5).bool(),
          'action_is_pad':torch.tensor([[False,True,True],[False,False,False]])}
        losses=torch.arange(84).float().reshape(2,3,14)
        with patch.object(p,'prepare_images',return_value=([],[])),patch.object(p.model,'forward_duo',return_value=losses):
            loss,_=p(b);per,_=p(b,reduction='none')
            torch.testing.assert_close(loss,(losses[0,0].sum()+losses[1].sum())/56)
            torch.testing.assert_close(per,torch.stack([losses[0,0].mean(),losses[1].mean()]))
        torch.testing.assert_close(p._gate(b[OBS_STATE][:,-1],b[ACTION]),torch.ones(2))
        self.assertEqual([n for n,_ in p.named_buffers() if n.startswith('duo_')],[])
        with self.assertRaises(ValueError):SmolVLADuoConfig(duo_gate_mode='rule')

    def test_checkpoint_roundtrip_and_strict_rejection(self):
        p=small_policy()
        with tempfile.TemporaryDirectory() as d:
            p.save_pretrained(d);cfg=PreTrainedConfig.from_pretrained(d,local_files_only=True)
            with patch.object(SmolVLADuoPolicy,'__init__',small_init):
                restored=SmolVLADuoPolicy.from_pretrained(d,config=cfg)
                for k,v in p.state_dict().items():torch.testing.assert_close(v,restored.state_dict()[k],rtol=0,atol=0)
                wrong_dtype={k:v.contiguous() for k,v in p.state_dict().items()}
                wrong_dtype['model.action_in_L.weight']=wrong_dtype['model.action_in_L.weight'].double()
                save_file(wrong_dtype,str(Path(d)/'model.safetensors'))
                with self.assertRaisesRegex(RuntimeError,'Checkpoint dtype mismatch'):
                    SmolVLADuoPolicy.from_pretrained(d,config=cfg)
                bad={k:v.contiguous() for k,v in p.state_dict().items() if k!='model.action_in_L.weight'}
                save_file(bad,str(Path(d)/'model.safetensors'))
                with self.assertRaisesRegex(RuntimeError,'Strict checkpoint load'):SmolVLADuoPolicy.from_pretrained(d,config=cfg)

    def test_base_conversion_after_loading_and_trunk_rejection(self):
        p=small_policy()
        with torch.no_grad():p.model.action_in_proj.weight.fill_(.123);p.model.action_out_proj.bias.fill_(.456)
        state={k:v.contiguous() for k,v in p.state_dict().items() if not(k.startswith('model.') and k.split('.')[1] in DUO_MODULES)}
        with tempfile.TemporaryDirectory() as d:
            p.config.save_pretrained(d);q=Path(d)/'config.json';c=json.loads(q.read_text());c['type']='smolvla';q.write_text(json.dumps(c))
            save_file(state,str(Path(d)/'model.safetensors'))
            with patch.object(SmolVLADuoPolicy,'__init__',small_init):
                restored=SmolVLADuoPolicy.from_pretrained(d,config=p.config)
                torch.testing.assert_close(restored.model.action_in_L.weight,p.model.action_in_proj.weight[:,:7])
                torch.testing.assert_close(restored.model.action_out_R.bias,p.model.action_out_proj.bias[7:14])
                del state['model.action_time_mlp_in.weight'];save_file(state,str(Path(d)/'model.safetensors'))
                with self.assertRaisesRegex(RuntimeError,'Strict checkpoint load'):SmolVLADuoPolicy.from_pretrained(d,config=p.config)


if __name__=='__main__':unittest.main(verbosity=2)
