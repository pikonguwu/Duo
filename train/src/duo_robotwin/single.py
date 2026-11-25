"""Original FLOWER FlowBlocks; one joint-action stream, no Duo modules."""
import functools
import torch
import torch.nn.functional as F
from flower.models.flower import FLOWERVLA
from flower.models.utils import generate_policy_prompt

class FlowerBaseline(FLOWERVLA):
    def __init__(self, vlm_path, chunk=50):
        super().__init__(vlm_path=vlm_path, freeze_florence=False, freeze_vision_tower=False,
            vlm_prompt_style='default', token_dropout=.1, multistep=chunk,
            num_sampling_steps=4, lowdim_obs_dim=14, action_dim=16, act_window_size=chunk,
            use_second_view=True, second_view_key='rgb_gripper', action_type_adaln=True,
            use_causal_attention=True, use_cross_attn=True, use_adaln_cond=False,
            use_readout_token=False, use_proprio=True, return_act_chunk=True,
            sampling_type='uniform', dit_dim=1024, n_heads=16, n_layers=12,
            attn_pdrop=.1, resid_pdrop=.1, mlp_pdrop=.1, use_rope=True,
            use_nope=False, query_seq_len=100, rope_theta=1000.,
            optimizer_type='adamw', optimizer=None, lr_scheduler=None, load_pretrained=False)
        self.chunk = chunk
        self.format_instruction = functools.partial(generate_policy_prompt,
            robot_name='PiPER-X', action_space='Joint Position', num_arms='2', prompt_style='minimal')
        # PiPER-X prompt retained for parity with the existing Duo runs (environment is ALOHA AgileX).
        for name in ('joint_single', 'eef_delta'):
            for modules in (self.action_encoders, self.action_decoders, self.adaln, self.proprio_encoders):
                if name in modules:
                    modules[name].requires_grad_(False)
        self.action_space_embedder.requires_grad_(False)
        # Upstream stores this as an unregistered tensor. Persist it for exact checkpoint reload.
        prompt = self.prompt_embeds.detach().clone()
        del self.prompt_embeds
        self.register_buffer('prompt_embeds', prompt)
        self.register_buffer('img_mean', torch.tensor([.485,.456,.406]).view(1,3,1,1), persistent=False)
        self.register_buffer('img_std', torch.tensor([.229,.224,.225]).view(1,3,1,1), persistent=False)

    def load_pretrained_head(self, path):
        sd = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        sd = sd.get('state_dict', sd)
        own, keep, mismatch, unknown = self.state_dict(), {}, [], []
        for key, value in sd.items():
            key = key.removeprefix('agent.').replace('.mlp.c_fc1.', '.mlp.fc1.').replace('.mlp.c_fc2.', '.mlp.fc2.').replace('.mlp.c_proj.', '.mlp.proj.')
            if key.startswith(('vlm.', 'prompt_embeds')) or key.endswith(('.cos','.sin','.q_cos','.q_sin','.k_cos','.k_sin')):
                continue
            if key not in own:
                unknown.append(key)
            elif own[key].shape != value.shape:
                mismatch.append(key)
            else:
                keep[key] = value
        missing_parameters = [n for n,p in self.named_parameters()
            if p.requires_grad and not n.startswith('vlm.') and n not in keep]
        allowed = {'cond_linear.weight', 'cond_norm.weight'} if self.cond_linear.in_features == 768 else set()
        if set(missing_parameters) - allowed:
            raise RuntimeError(f'Unexpected missing pretrained head parameters: {missing_parameters}')
        self.load_state_dict(keep, strict=False)
        return dict(loaded=len(keep), shape_mismatch=mismatch, unknown=unknown,
                    missing_trainable_head=missing_parameters, mode='head_only_vlm_from_florence')

    def encode_observations(self, batch):
        images = []
        for key in ('rgb_static', 'rgb_gripper', 'rgb_third'):
            x = batch[key].float() / 255.
            images.append(self.vlm._encode_image((x-self.img_mean)/self.img_std))
        image_features = torch.cat(images, dim=1)
        prompts = [self.format_instruction(t) for t in batch['lang_text']]
        text = self._get_text_embeddings(prompts, self.device).to(image_features.dtype)
        prompt = self.prompt_embeds.expand(len(text),-1,-1).to(image_features.dtype)
        merged = torch.cat([image_features,prompt,text], dim=1)
        features = self.vlm.get_encoder()(inputs_embeds=merged,
            attention_mask=torch.ones(merged.shape[:2], device=self.device)).last_hidden_state
        b = len(text)
        proprio = F.pad(batch['proprio'].float(), (0,2))
        if self.training:
            proprio = proprio * (torch.rand(b,1,device=self.device) > .1).float()
        return dict(features=self.vlm_token_dropout(features),
            frequency_embeds=self.frequency_embedder(torch.full((b,),30.,device=self.device)),
            action_type=torch.full((b,),2,device=self.device,dtype=torch.long),
            proprio=proprio, action_space_embeds=None, attention_mask=None)

    def encode_proprio(self, proprio, action_type, output_shape):
        return self.proprio_encoders['bimanual_nav'](proprio)

    def forward(self, batch):
        cond = self.encode_observations(batch)
        x1 = F.pad(batch['actions'].float(), (0,2))
        b = x1.shape[0]
        t = (torch.rand(1,device=self.device) + torch.arange(b,device=self.device)/b) % (1-1e-5)
        noise = torch.randn_like(x1)
        velocity = self.dit_forward((1-t[:,None,None])*x1+t[:,None,None]*noise,t,cond)
        error = ((noise-x1)-velocity).float()[...,:14].square()
        mask = batch['action_mask'].float()[...,None]
        return (error*mask).sum() / (mask.sum()*14).clamp(min=1)

    @torch.no_grad()
    def predict(self, batch):
        cond = self.encode_observations(batch)
        z = torch.randn(len(batch['proprio']),self.chunk,16,device=self.device)
        for i in range(4,0,-1):
            t = torch.full((len(z),),i/4.,device=self.device)
            z = z - .25*self.dit_forward(z,t,cond)
        return z[...,:14].clamp(-1,1)
