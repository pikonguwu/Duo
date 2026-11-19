"""Native FLOWER head, adapted only to the existing three-camera I42 batch."""
import sys
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import BIMANUAL_TYPE, FlowerBimanual


def _causal_mask_compat(module, args, kwargs):
    # The upstream attention passes both a mask and is_causal=True, rejected by this PyTorch version.
    if kwargs.get('is_causal') and kwargs.get('custom_attn_mask') is None:
        x = args[0]
        kwargs['custom_attn_mask'] = torch.ones(1, x.shape[1], x.shape[1], device=x.device, dtype=torch.bool).triu(1)
        kwargs['is_causal'] = False
    return args, kwargs


class FlowerNative(FlowerBimanual):
    def __init__(self, vlm_path, freeze_vlm=False, pretrained_head=None):
        super().__init__(vlm_path=vlm_path, action_dim=14, state_dim=14, chunk=50,
                         freeze_vlm=freeze_vlm, proprio_dropout=0.0, token_dropout=0.1,
                         dit_dim=1024, n_layers=12, n_heads=16, num_sampling_steps=4,
                         control_hz=30.0, robot_name="Aloha AgileX",
                         action_space_desc="Joint Position")
        assert self.vlm.config.text_config.d_model in (768, 1024)
        for block in self.dit:
            block.self_attn.register_forward_pre_hook(_causal_mask_compat, with_kwargs=True)
        # Florence is pretrained; action-head weights are loaded only when explicitly provided.
        self.pretrain_report = self.load_pretrained_head(pretrained_head) if pretrained_head else None
        if self.pretrain_report:
            mismatch = self.pretrain_report['shape_mismatch']
            if self.vlm.config.text_config.d_model == 768:
                assert all(k.startswith(('cond_linear.', 'cond_norm.')) for k, _, _ in mismatch), self.pretrain_report
            else:
                assert not mismatch, self.pretrain_report
            assert self.pretrain_report['dit_loaded'] == '240/264', self.pretrain_report

    def encode_observations(self, batch):
        device = self.device
        dtype = next(self.dit.parameters()).dtype
        cams = [self._prep_images(batch[k].to(device, non_blocking=True))
                for k in ('rgb_static', 'rgb_gripper', 'rgb_third')]
        prompts = [self.format_instruction(text) for text in batch['lang_text']]
        with torch.no_grad() if self.freeze_vlm else nullcontext():
            images = [self.vlm._encode_image(cam.to(dtype)) for cam in cams]
            text = self._get_text_embeddings(prompts, device).to(images[0].dtype)
            prompt = self.prompt_embeds.expand(len(cams[0]), -1, -1).to(device=device, dtype=text.dtype)
            merged = torch.cat((*images, prompt, text), dim=1)
            features = self.vlm.get_encoder()(
                inputs_embeds=merged, attention_mask=torch.ones(merged.shape[:2], device=device)
            ).last_hidden_state
        state = batch['proprio'].to(device, non_blocking=True).float()
        assert state.shape == (len(cams[0]), 14)
        return {
            'features': self.vlm_token_dropout(features),
            'frequency_embeds': self.frequency_embedder(torch.full((len(state),), 30.0, device=device)),
            'action_space_embeds': None,
            'action_type': torch.full((len(state),), BIMANUAL_TYPE, device=device, dtype=torch.long),
            'proprio': F.pad(state, (0, 2)),
            'attention_mask': None,
        }

    def forward(self, batch):
        return self.flow_loss(self.encode_observations(batch), batch['actions'], batch['action_mask'])
