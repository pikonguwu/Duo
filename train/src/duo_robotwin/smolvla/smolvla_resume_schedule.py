"""Serializable LR continuation anchored to the restored checkpoint, without an LR jump."""
import logging
import math
from dataclasses import dataclass
from torch.optim.lr_scheduler import LambdaLR
from lerobot.optim.schedulers import LRSchedulerConfig

@LRSchedulerConfig.register_subclass("smolvla_resume_cosine")
@dataclass
class SmolVLAResumeCosineConfig(LRSchedulerConfig):
    num_warmup_steps: int = 0
    anchor_step: int = 15000
    end_step: int = 100000
    anchor_lr: float = 1.677854441715581e-5
    decay_lr: float = 2.5e-6
    reference_lr: float = 1e-4

    def build(self, optimizer, num_training_steps):
        if self.end_step <= self.anchor_step or self.reference_lr <= 0:
            raise ValueError("Invalid resumed learning-rate schedule")
        if len(optimizer.param_groups) != 1:
            raise ValueError("This checkpoint has exactly one optimizer group")
        if num_training_steps != self.end_step:
            raise ValueError("Training target must equal the saved schedule end")
        def lr_lambda(step):
            progress = max(0.0, min(1.0, (step-self.anchor_step)/(self.end_step-self.anchor_step)))
            lr = self.decay_lr + 0.5*(self.anchor_lr-self.decay_lr)*(1+math.cos(math.pi*progress))
            return lr/self.reference_lr
        logging.info("Resume LR: step %s lr %.12g -> step %s lr %.12g", self.anchor_step, self.anchor_lr, self.end_step, self.decay_lr)
        return LambdaLR(optimizer, lr_lambda, last_epoch=-1)
