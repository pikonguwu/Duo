"""RoboDojo RGB observation -> normalized FLOWER batch -> absolute joint dictionaries."""
import hashlib
import numpy as np
import torch
from .data import Normalizer, resize_rgb


class InferenceSession:
    def __init__(self, policy, cfg, norm, arm_dims, ee_dims, seed=0, task=''):
        if list(arm_dims)!=[6,6] or list(ee_dims)!=[1,1]:
            raise ValueError('This trained FLOWER adapter expects dual six-joint arms and one gripper per arm')
        self.policy,self.cfg=policy,cfg
        # Early release checkpoints store only the model and training recipes.
        self.actions_per_chunk = cfg.get('eval', {}).get('actions_per_chunk', 16)
        if type(self.actions_per_chunk) is not int or not 1 <= self.actions_per_chunk <= cfg['model']['chunk']:
            raise ValueError('Invalid RoboDojo execution horizon')
        self.state_norm,self.action_norm=Normalizer(norm['state']),Normalizer(norm['action'])
        self.seed=int(seed)+int.from_bytes(hashlib.sha256(task.encode()).digest()[:4],'little')
        self.episode=-1
        self.reset()

    def reset(self):
        self.episode+=1
        self.observations={};self.calls={};self.active=[]

    def update(self, observations):
        ids=[]
        for index,obs in enumerate(observations):
            env=int(obs.get('env_idx',index))
            if env in ids:raise ValueError('Duplicate active environment index')
            ids.append(env)
            state=obs['state']
            vector=np.concatenate([np.asarray(state[k],dtype=np.float32).reshape(-1) for k in
                ('left_arm_joint_state','left_ee_joint_state','right_arm_joint_state','right_ee_joint_state')])
            if vector.shape!=(14,) or not np.isfinite(vector).all():raise ValueError('Invalid measured robot state')
            prompt=obs.get('instruction',obs.get('instructions'))
            if isinstance(prompt,list) and len(prompt)==1:prompt=prompt[0]
            if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Missing task instruction')
            cameras={dst:resize_rgb(obs['vision'][src]['color']) for src,dst in
                [('cam_head','rgb_static'),('cam_left_wrist','rgb_gripper'),('cam_right_wrist','rgb_third')]}
            self.observations[env]=dict(**cameras,proprio=self.state_norm(vector),lang_text=prompt)
        self.active=ids

    def actions(self, ids=None):
        ids=self.active if ids is None else list(map(int,ids))
        if not ids:return []
        if len(set(ids))!=len(ids):raise ValueError('Repeated environment index')
        if not set(ids)<=self.observations.keys():raise ValueError('Observation missing for requested environment')
        device=next(self.policy.parameters()).device
        batch={key:torch.from_numpy(np.stack([self.observations[i][key] for i in ids])).to(device)
               for key in ('rgb_static','rgb_gripper','rgb_third','proprio')}
        batch['lang_text']=[self.observations[i]['lang_text'] for i in ids]
        noises=[]
        for env in ids:
            count=self.calls.get(env,0)
            seed=(self.seed+1_000_003*self.episode+1009*env+count)%(2**63-1)
            g=torch.Generator().manual_seed(seed)
            noises.append(torch.randn(self.cfg['model']['chunk'],14,generator=g));self.calls[env]=count+1
        with torch.inference_mode(),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
            prediction=self.policy.predict(batch,torch.stack(noises).to(device)).float().cpu().numpy()
        if prediction.shape!=(len(ids),self.cfg['model']['chunk'],14) or not np.isfinite(prediction).all():
            raise ValueError('Invalid model action chunk')
        actions=self.action_norm.inverse(prediction)
        actions[..., [6,13]]=np.clip(actions[..., [6,13]],0,1)
        return [[{'left_arm_joint_state':a[:6].copy(),'left_ee_joint_state':a[6:7].copy(),
                  'right_arm_joint_state':a[7:13].copy(),'right_ee_joint_state':a[13:14].copy()}
                 for a in seq[:self.actions_per_chunk]] for seq in actions]
