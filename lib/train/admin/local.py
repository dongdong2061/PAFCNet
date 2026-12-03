from pathlib import Path


class EnvironmentSettings:
    def __init__(self):
        project = Path(__file__).resolve().parents[3]
        self.workspace_dir = str(project)
        self.tensorboard_dir = str(project / 'tensorboard')
        self.pretrained_networks = str(project / 'pretrained_networks')
        self.got10k_val_dir = str(project / 'data' / 'got10k' / 'val')
        self.lasot_lmdb_dir = str(project / 'data' / 'lasot_lmdb')
        self.got10k_lmdb_dir = str(project / 'data' / 'got10k_lmdb')
        self.trackingnet_lmdb_dir = str(project / 'data' / 'trackingnet_lmdb')
        self.coco_lmdb_dir = str(project / 'data' / 'coco_lmdb')
        self.coco_dir = str(project / 'data' / 'coco')
        self.lasot_dir = str(project / 'data' / 'lasot')
        self.got10k_dir = str(project / 'data' / 'got10k' / 'train')
        self.trackingnet_dir = str(project / 'data' / 'trackingnet')
        self.depthtrack_dir = str(project / 'data' / 'depthtrack' / 'train')
        self.lasher_dir = str(project / 'data' / 'LasHeR')
        self.visevent_dir = str(project / 'data' / 'visevent' / 'train')
