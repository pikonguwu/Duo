import os
from pathlib import Path
import torch
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info
from flower_robodojo.inference import InferenceSession
from flower_robodojo.model import FlowerPolicy
from flower_robodojo.protocol import validate_model_contract


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
        if model_cfg['action_type']!='joint' or model_cfg['env_cfg_type']!='arx_x5':
            raise ValueError('FLOWER RoboDojo requires arx_x5 joint actions')
        # Official shared resolver, including absolute run directories and ckpt_name naming.
        root=resolve_checkpoint_root(model_cfg, Path(__file__).resolve().parent/'checkpoints')
        path=Path(root)/'final.pt'
        if not path.is_file():raise FileNotFoundError(path)
        ck=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
        cfg=ck['config']
        if not ck.get('complete') or ck['step']!=cfg['train']['updates']:
            raise ValueError('An incomplete or selected intermediate checkpoint cannot enter formal evaluation')
        variant=cfg['model']['variant']
        validate_model_contract(cfg['model'])
        if variant not in ('baseline','duo') or cfg['model']['vlm_variant']!='large':raise ValueError('Wrong experiment')
        torch.manual_seed(cfg['train']['seed'])
        florence_path = model_cfg.get('florence_path') or os.environ.get('DUO_FLORENCE')
        if florence_path:
            cfg['model']['vlm_path'] = florence_path
        policy=FlowerPolicy(cfg['model'])
        policy.load_state_dict(ck['model'],strict=True)
        policy.to(model_cfg.get('device','cuda')).eval()
        self.model=policy
        self.model_cfg=dict(model_cfg)
        dims=get_robot_action_dim_info(model_cfg['env_cfg_type'])
        self.session=InferenceSession(policy,cfg,ck['norm'],dims['arm_dim'],dims['ee_dim'],model_cfg['seed'],model_cfg['task_name'])

    def reset(self):self.session.reset()
    def update_obs(self,obs):self.session.update([obs])
    def update_obs_batch(self,obs_list):self.session.update(obs_list)
    def get_action(self):return self.session.actions(self.session.active[:1])[0]
    def get_action_batch(self,env_idx_list=None,obs=None):
        # Pinned official template uses the older 'obs' keyword for the index list.
        return self.session.actions(env_idx_list if env_idx_list is not None else obs)
