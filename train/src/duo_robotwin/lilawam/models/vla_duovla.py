"""LiLa action head with the shared-expert architecture from FLOWER-Duo.

Sequence: [shared observation prefix, state_L, actions_L, state_R, actions_R].
Both arms use positions 0..H and one DiT; cross-arm attention is always open.
LiLa's SinCos encoding, vision adapters, flow convention and losses are retained.
"""
import torch
from torch import nn

from .vla_model_fm import VLAModel, get_1d_sincos_pos_embed


class DuoVLAModel(VLAModel):
    def __init__(self, **kwargs):
        if (kwargs.get('action_dim', 14), kwargs.get('proprio_dim', 16),
                kwargs.get('proprio_len', 1), kwargs.get('state_inject_start', 0)) != (14, 16, 1, 0):
            raise ValueError('RoboTwin DuoVLA requires action_dim=14, proprio_dim=16, '
                             'proprio_len=1 and state_inject_start=0')
        super().__init__(**kwargs)
        # Keep common initialization and the subsequent training RNG identical to baseline.
        with torch.random.fork_rng(devices=[]):
            self.action_in_L = nn.Linear(7, self.hidden_dim)
            self.action_in_R = nn.Linear(7, self.hidden_dim)
            self.action_out_L = nn.Linear(self.hidden_dim, 7)
            self.action_out_R = nn.Linear(self.hidden_dim, 7)
            self.state_in_L = nn.Linear(9, self.hidden_dim)
            self.state_in_R = nn.Linear(9, self.hidden_dim)
            self.stream_embed = nn.Parameter(torch.empty(2, self.hidden_dim))
            nn.init.normal_(self.stream_embed, std=0.02)
            with torch.no_grad():
                for arm, input_proj, output_proj, state_proj in (
                    (0, self.action_in_L, self.action_out_L, self.state_in_L),
                    (1, self.action_in_R, self.action_out_R, self.state_in_R),
                ):
                    section = slice(arm * 7, (arm + 1) * 7)
                    input_proj.weight.copy_(self.action_proj.weight[:, section])
                    input_proj.bias.copy_(self.action_proj.bias)
                    output_proj.weight.copy_(self.output_proj.weight[section])
                    output_proj.bias.copy_(self.output_proj.bias[section])
                    nn.init.zeros_(state_proj.weight)
                    nn.init.zeros_(state_proj.bias)
        del self.action_proj, self.output_proj, self.proprio_proj
        self.action_pos_emb = get_1d_sincos_pos_embed(self.hidden_dim, self.action_len + 1)[:, 1:]

    def attention_mask(self, prefix_len, device):
        """MultiheadAttention convention: True blocks a query/key pair."""
        positions = torch.arange(self.action_len + 1, device=device).repeat(2)
        suffix_len = len(positions)
        mask = torch.zeros(prefix_len + suffix_len, prefix_len + suffix_len,
                           dtype=torch.bool, device=device)
        # Prefix must never read suffix: otherwise a later layer leaks future actions.
        mask[:prefix_len, prefix_len:] = True
        mask[prefix_len:, prefix_len:] = positions[None, :] > positions[:, None]
        return mask

    def forward(self, t, noisy_actions, qpos_history=None,
                dino_features_list=None, task_cond=None):
        batch = noisy_actions.shape[0]
        if noisy_actions.shape != (batch, self.action_len, 14):
            raise ValueError(f'Expected actions (B, {self.action_len}, 14)')
        if qpos_history is None or qpos_history.shape != (batch, 1, 16):
            raise ValueError('Expected RoboTwin state (B, 1, 16)')

        prefix = []
        if self.num_registers > 0:
            prefix.append(self.register_tokens.expand(batch, -1, -1))
        if self.use_task_cond:
            if task_cond is None:
                raise ValueError('Task condition is required by this model')
            prefix.append(self.task_cond_proj(task_cond).unsqueeze(1) + self.type_emb_task_cond)
        if dino_features_list is not None:
            if len(dino_features_list) != self.num_dino_layers:
                raise ValueError(f'Expected {self.num_dino_layers} DINO feature layers')
            if self.fusion_mode == 'concat':
                fused = self.concat_fusion(dino_features_list)
                prefix.append(self.dino_adapters[0](fused) + self.type_emb_dino_layers[0])
            else:
                for adapter, features, type_emb in zip(
                        self.dino_adapters, dino_features_list, self.type_emb_dino_layers):
                    prefix.append(adapter(features) + type_emb)
        prefix_len = sum(x.shape[1] for x in prefix)

        presence = torch.ones_like(qpos_history[..., :1])
        left_state = self.state_in_L(torch.cat((qpos_history[..., :8], presence), dim=-1))
        right_state = self.state_in_R(torch.cat((qpos_history[..., 8:], presence), dim=-1))
        state_position = self.proprio_pos_emb + self.type_emb_proprio
        action_position = self.action_pos_emb + self.type_emb_action
        suffix = [
            left_state + state_position + self.stream_embed[0],
            self.action_in_L(noisy_actions[..., :7]) + action_position + self.stream_embed[0],
            right_state + state_position + self.stream_embed[1],
            self.action_in_R(noisy_actions[..., 7:]) + action_position + self.stream_embed[1],
        ]
        x = torch.cat(prefix + suffix, dim=1)
        t_emb = self.time_mlp(t)
        mask = self.attention_mask(prefix_len, x.device)
        for block in self.blocks:
            x = block(x, t_emb, attn_mask=mask)
        x = self.final_norm(x)
        left_state_idx = prefix_len
        right_state_idx = prefix_len + self.action_len + 1
        velocity = torch.cat((
            self.action_out_L(x[:, left_state_idx + 1:right_state_idx]),
            self.action_out_R(x[:, right_state_idx + 1:]),
        ), dim=-1)
        # Retain observation-only memory for LiLa's existing future-feature decoder.
        cond_tokens = torch.cat((x[:, left_state_idx:left_state_idx + 1],
                                 x[:, right_state_idx:right_state_idx + 1],
                                 x[:, :prefix_len]), dim=1)
        return {'final_pred': velocity, 'cond_tokens': cond_tokens}
