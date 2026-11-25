"""FLOWER baseline and the shared-weight FLOWER Duo architecture.

The baseline keeps FLOWER's causal joint-action stream and global proprio AdaLN.
Duo uses own-arm state/action streams, time-causal attention over both arms,
and repeated per-arm RoPE positions. Formal training and inference keep the gate open.
"""
import copy
import types
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .vendor.compat import Mlp, RmsNorm
from .vendor.flower_blocks import FlowBlock, TimestepEmbedder, FreqEmbedder, SharedAdaLNController, stateless_norm, apply_rotary_pos_emb
from .protocol import validate_model_contract


def suffix_allowed(gate, horizon):
    if gate.ndim != 1 or not torch.all((gate == 0) | (gate == 1)):
        raise ValueError('Shared-Duo gate must contain only 0 or 1')
    s = horizon + 1
    pos = torch.arange(s, device=gate.device)
    causal = pos[None, :] <= pos[:, None]
    mask = torch.zeros(len(gate), 2*s, 2*s, dtype=torch.bool, device=gate.device)
    mask[:, :s, :s] = causal
    mask[:, s:, s:] = causal
    cross = causal[None] & gate.bool()[:, None, None]
    mask[:, :s, s:] = cross
    mask[:, s:, :s] = cross
    return mask


def shared_duo_attention(self, x, custom_attn_mask=None, is_causal=False):
    """Explicit-position attention; derive positions per call for recomputation."""
    b, tokens, width = x.shape
    if tokens % 2:
        raise ValueError('Shared-Duo expects two equally sized state/action streams')
    qkv = self.qkv(x).reshape(b, tokens, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    positions = torch.arange(tokens // 2, device=x.device).repeat(2)
    q, k = apply_rotary_pos_emb(q, k, self.cos, self.sin, position_ids=positions)
    mask = None if custom_attn_mask is None else custom_attn_mask.unsqueeze(1).expand(-1, self.n_heads, -1, -1)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else ~mask,
        dropout_p=self.attn_dropout.p if self.training else 0.0, scale=self.scale)
    return self.resid_dropout(self.proj(out.transpose(1, 2).reshape(b, tokens, width)))


class FlowerHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        validate_model_contract(cfg)
        self.cfg = copy.deepcopy(cfg)
        dim, hidden = cfg['dit_dim'], cfg['vlm_hidden_dim']
        self.cond_norm = RmsNorm(hidden)
        self.cond_linear = nn.Linear(hidden, dim, bias=False)
        self.context_dropout = nn.Dropout(cfg['dropout'])
        self.t_embedder = TimestepEmbedder(dim)
        self.frequency_embedder = FreqEmbedder(dim)
        self.action_encoders = nn.ModuleDict({'bimanual_nav': Mlp(16, dim, dim)})
        self.action_decoders = nn.ModuleDict({'bimanual_nav': nn.Linear(dim, 16)})
        self.proprio_encoders = nn.ModuleDict({'bimanual_nav': Mlp(16, dim, dim, drop=.2)})
        self.adaln = nn.ModuleDict({'bimanual_nav': SharedAdaLNController(dim, dim, use_cross_attn=True)})
        self.dit = nn.ModuleList([FlowBlock(dim, cfg['heads'], attn_pdrop=cfg['dropout'],
            resid_pdrop=cfg['dropout'], mlp_pdrop=cfg['dropout'], use_cross_attn=True,
            use_rope=True, query_seq_len=max(120, 2*(cfg['chunk']+1)), rope_theta=1000.)
            for _ in range(cfg['layers'])])
        if cfg['variant'] == 'duo':
            self._add_duo()

    def _add_duo(self):
        dim = self.cfg['dit_dim']
        self.action_in_L, self.action_in_R = Mlp(7, dim, dim), Mlp(7, dim, dim)
        self.action_out_L, self.action_out_R = nn.Linear(dim, 7), nn.Linear(dim, 7)
        self.state_in_L, self.state_in_R = nn.Linear(8, dim), nn.Linear(8, dim)
        self.stream_embed = nn.Parameter(torch.empty(2, dim))
        nn.init.normal_(self.stream_embed, std=.02)
        for m in (self.state_in_L, self.state_in_R):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        for bank in (self.action_encoders, self.action_decoders, self.proprio_encoders):
            bank.requires_grad_(False)
        for block in self.dit:
            block.self_attn.forward = types.MethodType(shared_duo_attention, block.self_attn)
        self.init_duo_from_base()

    @torch.no_grad()
    def init_duo_from_base(self):
        if self.cfg['variant'] != 'duo':
            return
        src = self.action_encoders['bimanual_nav']
        out = self.action_decoders['bimanual_nav']
        for start, enc, dec in ((0, self.action_in_L, self.action_out_L), (7, self.action_in_R, self.action_out_R)):
            enc.fc1.weight.copy_(src.fc1.weight[:, start:start+7])
            enc.fc1.bias.copy_(src.fc1.bias)
            enc.fc2.load_state_dict(src.fc2.state_dict())
            dec.weight.copy_(out.weight[start:start+7]); dec.bias.copy_(out.bias[start:start+7])

    def load_oxe(self, state):
        state = state.get('state_dict', state.get('model', state))
        own = self.state_dict()
        mapped, skipped = {}, []
        for name, tensor in state.items():
            key = name.removeprefix('agent.').removeprefix('head.')
            key = key.replace('.mlp.c_fc1.', '.mlp.fc1.').replace('.mlp.c_fc2.', '.mlp.fc2.').replace('.mlp.c_proj.', '.mlp.proj.')
            if key not in own or key.endswith(('.cos', '.sin', '.q_cos', '.q_sin', '.k_cos', '.k_sin')):
                skipped.append(key); continue
            if own[key].shape != tensor.shape:
                raise ValueError(f'Pretrained tensor shape mismatch: {key}, {tensor.shape} != {own[key].shape}')
            mapped[key] = tensor
        duo_prefixes = ('action_in_', 'action_out_', 'state_in_', 'stream_embed')
        required = {n for n, _ in self.named_parameters() if not n.startswith(duo_prefixes)}
        missing = required - mapped.keys()
        if missing:
            raise ValueError(f'Incomplete OXE head initialization: {sorted(missing)}')
        self.load_state_dict(mapped, strict=False)
        self.init_duo_from_base()
        return {'loaded': len(mapped), 'skipped': skipped, 'missing_required': []}

    def prepare_context(self, features):
        # Original baseline drops VLM features; Shared-Duo drops projected context.
        if self.cfg['variant'] == 'baseline':
            features = self.context_dropout(features)
        context = self.cond_linear(self.cond_norm(features))
        return self.context_dropout(context) if self.cfg['variant'] == 'duo' else context

    def velocity(self, z, t, features, state, gate=None, context_mask=None):
        context = self.prepare_context(features)
        freq = self.frequency_embedder(torch.full_like(t, float(self.cfg['control_hz'])))
        cond = stateless_norm(self.t_embedder(t)) + stateless_norm(freq)
        mask = None
        if self.cfg['variant'] == 'baseline':
            cond = cond + stateless_norm(self.proprio_encoders['bimanual_nav'](F.pad(state, (0, 2))))
            x = self.action_encoders['bimanual_nav'](F.pad(z, (0, 2)))
            # Explicit blocked mask avoids simultaneously passing a causal mask and is_causal to SDPA.
            mask = torch.triu(torch.ones(len(z), z.shape[1], z.shape[1], dtype=torch.bool, device=z.device), 1)
        else:
            flags = torch.ones(len(z), 1, device=z.device, dtype=state.dtype)
            sl = self.state_in_L(torch.cat([state[:, :7], flags], -1))[:, None]
            sr = self.state_in_R(torch.cat([state[:, 7:], flags], -1))[:, None]
            left = torch.cat([sl, self.action_in_L(z[..., :7])], 1) + self.stream_embed[0]
            right = torch.cat([sr, self.action_in_R(z[..., 7:])], 1) + self.stream_embed[1]
            x = torch.cat([left, right], 1)
            if gate is None:
                gate = torch.ones(len(z), device=z.device)
            mask = ~suffix_allowed(gate, z.shape[1])  # FLOWER uses True=blocked.
        global_adaln = self.adaln['bimanual_nav'](cond)
        for layer in self.dit:
            def run(x, cond, context, layer=layer):
                return layer(x, cond, context=context, custom_attn_mask=mask,
                             is_causal=False, global_adaln=global_adaln, custom_cross_attn_mask=context_mask)
            if self.cfg.get('gradient_checkpointing', False) and self.training:
                x = checkpoint(run, x, cond, context, use_reentrant=False)
            else:
                x = run(x, cond, context)
        if self.cfg['variant'] == 'baseline':
            return self.action_decoders['bimanual_nav'](x)[..., :14]
        h = z.shape[1]
        return torch.cat([self.action_out_L(x[:, 1:h+1]), self.action_out_R(x[:, h+2:])], -1)


class FlowerPolicy(nn.Module):
    def __init__(self, cfg, vlm=None, tokenizer=None):
        super().__init__()
        validate_model_contract(cfg)
        self.cfg = copy.deepcopy(cfg)
        if vlm is None:
            from transformers import AutoModelForCausalLM, AutoProcessor
            vlm = AutoModelForCausalLM.from_pretrained(cfg['vlm_path'], trust_remote_code=True, local_files_only=True,
                                                     attn_implementation='eager')
            tokenizer = AutoProcessor.from_pretrained(cfg['vlm_path'], trust_remote_code=True, local_files_only=True).tokenizer
        self.vlm, self.tokenizer = vlm, tokenizer
        tokenizer.add_special_tokens({'additional_special_tokens': ['<Flow>']})
        self.vlm.resize_token_embeddings(len(tokenizer))
        if self.vlm.config.text_config.d_model != cfg['vlm_hidden_dim']:
            raise ValueError('Expected Florence-2-large hidden dimension; wrong VLM checkpoint')
        with torch.no_grad():
            token = torch.tensor(tokenizer.convert_tokens_to_ids('<Flow>'), device=self.vlm.get_input_embeddings().weight.device)
            self.register_buffer('prompt_embeds', self.vlm.get_input_embeddings()(token).detach()[None, None].clone())
        if hasattr(self.vlm.language_model.model, 'decoder'):
            del self.vlm.language_model.model.decoder
        if hasattr(self.vlm.language_model, 'lm_head'):
            del self.vlm.language_model.lm_head
        if cfg.get('gradient_checkpointing', False):
            self.vlm.gradient_checkpointing_enable()
        self.head = FlowerHead(cfg)
        self.register_buffer('img_mean', torch.tensor([.485,.456,.406])[None,:,None,None], persistent=False)
        self.register_buffer('img_std', torch.tensor([.229,.224,.225])[None,:,None,None], persistent=False)

    def encode(self, batch):
        images = [self.vlm._encode_image((batch[k].float()/255-self.img_mean)/self.img_std)
                  for k in ('rgb_static','rgb_gripper','rgb_third')]
        image = torch.cat(images, 1)
        prompts = [f'Agent Type: 2-arm ARX X5, Action Space: Joint Position, Task Instruction: {s}' for s in batch['lang_text']]
        tokens = self.tokenizer(prompts, return_tensors='pt', padding=True, truncation=True, max_length=256).to(image.device)
        text = self.vlm.get_input_embeddings()(tokens.input_ids).to(image.dtype)
        prefix = torch.cat([image, self.prompt_embeds.expand(len(text),-1,-1).to(image.dtype)], 1)
        mask = torch.cat([torch.ones(prefix.shape[:2],device=image.device,dtype=tokens.attention_mask.dtype), tokens.attention_mask], 1)
        features = self.vlm.get_encoder()(inputs_embeds=torch.cat([prefix,text],1), attention_mask=mask).last_hidden_state
        # Cross-attention uses True=allowed for context, unlike self-attention.
        return features, mask.bool()

    def forward(self, batch, noise, time, state_keep):
        features, context_mask = self.encode(batch)
        # Shared-Duo always provides both own-arm states, with presence flags of one.
        state = batch['proprio'] if self.cfg['variant'] == 'duo' else batch['proprio'] * state_keep[:, None]
        target = batch['actions'].float()
        z = (1-time[:,None,None])*target + time[:,None,None]*noise
        v = self.head.velocity(z, time, features, state, context_mask=context_mask)
        # Return numerator: training normalizes ONCE over the whole global batch, not each microbatch.
        error = (v.float() - (noise-target)).square()
        return (error * batch['action_mask'][...,None]).sum()

    @torch.inference_mode()
    def predict(self, batch, noise):
        features, context_mask = self.encode(batch)
        z = noise
        n = self.cfg['sampling_steps']
        for i in range(n, 0, -1):
            t = torch.full((len(z),), i/n, device=z.device)
            z = z - self.head.velocity(z, t, features, batch['proprio'], context_mask=context_mask).float()/n
        return z.clamp(-1, 1)
