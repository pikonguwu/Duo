"""The official pretraining entry point, shared with the simulation Large Duo recipe."""
from .flower_dataset import file_hash
from duo_robotwin.shared import FlowerSharedDuo


def build_model(cfg, *, official=True):
    if cfg['init_mode'] != 'official_flower_large':
        raise ValueError('This run requires official FLOWER Large initialization')
    if official and file_hash(cfg['pretrained_head']) != cfg['init_sha256']:
        raise ValueError('Official FLOWER checkpoint SHA256 mismatch')
    # FlowerSharedDuo loads the joint pretrained head BEFORE deriving its arm projections.
    model = FlowerSharedDuo(cfg['vlm'], chunk=cfg['chunk'], freeze_vlm=False,
                            dit_dim=1024, n_layers=12, n_heads=16,
                            robot_name=cfg['robot_name'], sample_steps=cfg['sampling_steps'], gate=cfg['gate'],
                            pretrained_head=cfg['pretrained_head'] if official else None)
    if model.cond_linear.in_features != 1024 or len(model.dit) != 12:
        raise ValueError('Expected the Large Florence/DiT architecture')
    if official:
        report = model.pretrain_report
        if (report['loaded'] != 280 or report['dit_loaded'] != '240/264'
                or report['shape_mismatch'] or report['unknown_keys']
                or len(report['head_missing']) != 24
                or any(not key.endswith(('.cos', '.sin')) for key in report['head_missing'])):
            raise ValueError('Incomplete official FLOWER Large initialization: ' + str(report))
    return model
