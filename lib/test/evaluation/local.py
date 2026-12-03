from pathlib import Path

from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()
    project = Path(__file__).resolve().parents[3]


    settings.davis_dir = ''
    settings.got10k_lmdb_path = str(project / 'data' / 'got10k_lmdb')
    settings.got10k_path = str(project / 'data' / 'got10k')
    settings.got_packed_results_path = ''
    settings.got_reports_path = ''
    settings.itb_path = str(project / 'data' / 'itb')
    settings.lasot_extension_subset_path_path = str(project / 'data' / 'lasot_extension_subset')
    settings.lasot_lmdb_path = str(project / 'data' / 'lasot_lmdb')
    settings.lasot_path = str(project / 'data' / 'lasot')
    settings.network_path = str(project / 'output' / 'test' / 'networks')
    settings.nfs_path = str(project / 'data' / 'nfs')
    settings.otb_path = str(project / 'data' / 'otb')
    settings.prj_dir = str(project)
    settings.result_plot_path = str(project / 'output' / 'test' / 'result_plots')
    settings.results_path = str(project / 'output' / 'test' / 'tracking_results')
    settings.save_dir = str(project / 'output')
    settings.segmentation_path = str(project / 'output' / 'test' / 'segmentation_results')
    settings.tc128_path = str(project / 'data' / 'TC128')
    settings.tn_packed_results_path = ''
    settings.tnl2k_path = str(project / 'data' / 'tnl2k')
    settings.tpl_path = ''
    settings.trackingnet_path = str(project / 'data' / 'trackingnet')
    settings.uav_path = str(project / 'data' / 'uav')
    settings.vot18_path = str(project / 'data' / 'vot2018')
    settings.vot22_path = str(project / 'data' / 'vot2022')
    settings.vot_path = str(project / 'data' / 'VOT2019')
    settings.youtubevos_dir = ''
    settings.lasher_path = str(project / 'data' / 'LasHeR')

    return settings
