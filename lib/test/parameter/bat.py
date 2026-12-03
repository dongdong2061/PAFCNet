from copy import deepcopy
from pathlib import Path

from lib.config.bat.config import cfg, update_config_from_file
from lib.test.evaluation.environment import env_settings
from lib.test.utils import TrackerParams


def parameters(yaml_name: str, epoch=None, *, checkpoint=None, device='auto'):
    settings = env_settings()
    project = Path(settings.prj_dir)
    config = deepcopy(cfg)
    update_config_from_file(project / 'experiments' / 'bat' / f'{yaml_name}.yaml', config)

    params = TrackerParams()
    params.cfg = config
    params.template_factor = config.TEST.TEMPLATE_FACTOR
    params.template_size = config.TEST.TEMPLATE_SIZE
    params.search_factor = config.TEST.SEARCH_FACTOR
    params.search_size = config.TEST.SEARCH_SIZE
    params.device = device
    params.save_all_boxes = False

    if checkpoint is None:
        epoch = 30 if epoch is None else epoch
        filename = f'BATrack_ep{epoch:04d}.pth.tar'
        checkpoint = Path(settings.save_dir) / 'checkpoints' / 'train' / 'bat' / yaml_name / filename
        if yaml_name == 'rgbt_192_384' and not checkpoint.is_file():
            checkpoint = project.parent / '384x384' / 'checkpoints' / filename
    params.checkpoint = str(Path(checkpoint).expanduser().resolve())
    return params
