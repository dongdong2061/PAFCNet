import argparse
import multiprocessing
import os
from functools import partial
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.dataset.LasHeR_trainingSet import get_frame


LASHER_SEQUENCES = ['10runone', '11leftboy', '11runtwo', '1blackteacher', '1boycoming', '1stcol4thboy', '1strowleftboyturning', '1strowrightdrillmaster', '1strowrightgirl3540', '2girl', '2girlup', '2runseven', '3bike1', '3men', '3pinkleft', '3rdfatboy', '3rdgrouplastboy', '3thmoto', '4men', '4thboywithwhite', '7rightorangegirl', 'AQgirlwalkinrain', 'AQtruck2north', 'ab_bikeoccluded', 'ab_blkskirtgirl', 'ab_bolstershaking', 'ab_girlchoosesbike', 'ab_girlcrossroad', 'ab_pingpongball2', 'ab_rightlowerredcup_quezhen', 'ab_whiteboywithbluebag', 'advancedredcup', 'baggirl', 'ballshootatthebasket3times', 'basketball849', 'basketballathand', 'basketboy', 'bawgirl', 'belowdarkgirl', 'besom3', 'bike', 'bike2left', 'bike2trees', 'bikeboy', 'bikeboyintodark', 'bikeboyright', 'bikeboyturn', 'bikeboyturntimes', 'bikeboywithumbrella', 'bikefromlight', 'bikegoindark', 'bikeinrain', 'biketurnright', 'blackboy', 'blackboyoncall', 'blackcarturn', 'blackdown', 'blackgirl', 'blkboy`shead', 'blkboyback', 'blkboybetweenredandwhite', 'blkboydown', 'blkboyhead', 'blkboylefttheNo_21', 'blkboystand', 'blkboytakesumbrella', 'blkcaratfrontbluebus', 'blkgirlumbrella', 'blkhairgirltakingblkbag', 'blkmoto2north', 'blkstandboy', 'blktribikecome', 'blueboy', 'blueboy421', 'bluebuscoming', 'bluegirlbiketurn', 'bottlebetweenboy`sfeet', 'boy2basketballground', 'boy2buildings', 'boy2trees', 'boy2treesfindbike', 'boy`headwithouthat', 'boy`sheadingreycol', 'boyaftertree', 'boyaroundtrees', 'boyatdoorturnright', 'boydownplatform', 'boyfromdark', 'boyinlight', 'boyinplatform', 'boyinsnowfield3', 'boyleftblkrunning2crowd', 'boylefttheNo_9boy', 'boyoncall', 'boyplayphone', 'boyride2path', 'boyruninsnow', 'boyscomeleft', 'boyshead9684', 'boyss', 'boytakingbasketballfollowing', 'boytakingplate2left', 'boyunder2baskets', 'boywaitgirl', 'boywalkinginsnow2', 'broom', 'carbehindtrees', 'carcomeonlight', 'carcomingfromlight', 'carcominginlight', 'carlight2', 'carlightcome2', 'caronlight', 'carturn117', 'carwillturn', 'catbrown2', 'catbrownback2bush', 'couple', 'darkcarturn', 'darkgirl', 'darkouterwhiteboy', 'darktreesboy', 'drillmaster1117', 'drillmasterfollowingatright', 'farfatboy', 'firstexercisebook', 'foamatgirl`srighthand', 'foldedfolderatlefthand', 'girl2left3man1', 'girl`sblkbag', 'girlafterglassdoor', 'girldownstairfromlight', 'girlfromlight_quezhen', 'girlinrain', 'girllongskirt', 'girlof2leaders', 'girlrightthewautress', 'girlunderthestreetlamp', 'guardunderthecolumn', 'hugboy', 'hyalinepaperfrontface', 'large', 'lastleftgirl', 'leftblkTboy', 'leftbottle2hang', 'leftboy2jointhe4', 'leftboyoutofthetroop', 'leftchair', 'lefterbike', 'leftexcersicebookyellow', 'leftfarboycomingpicktheball', "leftgirl'swhitebag", 'lefthyalinepaper2rgb', 'lefthyalinepaperfrontpants', 'leftmirror', 'leftmirrorlikesky', 'leftmirrorside', 'leftopenexersicebook', 'leftpingpongball', 'leftrushingboy', 'leftunderbasket', 'leftuphand', 'littelbabycryingforahug', 'lowerfoamboard', 'mandownstair', 'manfromtoilet', 'mangetsoff', 'manoncall', 'mansimiliar', 'mantostartcar', 'midblkgirl', 'midboyNo_9', 'middrillmaster', 'midgreyboyrunningcoming', 'midof3girls', 'midredboy', 'midrunboywithwhite', 'minibus', 'minibusgoes2left', 'moto', 'motocomeonlight', 'motogoesaloongS', 'mototaking2boys306', 'mototurneast', 'motowithbluetop', 'pingpingpad3', 'pinkwithblktopcup', 'raincarturn', 'rainycarcome_ab', 'redboygoright', 'redcarcominginlight', 'redetricycle', 'redmidboy', 'redroadlatboy', 'redtricycle', 'right2ndflagformath', 'right5thflag', 'rightbike', 'rightbike-gai', 'rightblkboy4386', 'rightblkboystand', 'rightblkfatboyleftwhite', 'rightbluewhite', 'rightbottlecomes', 'rightboy504', 'rightcameraman', 'rightcar-chongT', 'rightcomingstrongboy', 'rightdarksingleman', 'rightgirltakingcup', 'rightwaiter1_quezhen', 'runningcameragirl', 'shinybikeboy2left', 'shinycarcoming', 'shinycarcoming2', 'silvercarturn', 'small-gai', 'standblkboy', 'swan_0109', 'truckgonorth', 'turning1strowleft2ndboy', 'umbreboyoncall', 'umbrella', 'umbrellabyboy', 'umbrellawillbefold', 'umbrellawillopen', 'waitresscoming', 'whitebikebelow', 'whiteboyrightcoccergoal', 'whitecarcomeinrain', 'whitecarturn683', 'whitecarturnleft', 'whitecarturnright', 'whitefardown', 'whitefargirl', 'whitegirlinlight', 'whitegirltakingchopsticks', 'whiteofboys', 'whiteridingbike', 'whiterunningboy', 'whiteskirtgirlcomingfromgoal', 'whitesuvturn', 'womanback2car', 'yellowgirl118', 'yellowskirt']


def genConfig(seq_path, set_type):
    seq_path = str(seq_path)
    if set_type == 'RGBT234':
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if os.path.splitext(p)[1] == '.jpg'])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if os.path.splitext(p)[1] == '.jpg'])

        RGB_gt = np.loadtxt(seq_path + '/visible.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/infrared.txt', delimiter=',')

    elif set_type == 'RGBT210':
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if os.path.splitext(p)[1] == '.jpg'])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if os.path.splitext(p)[1] == '.jpg'])

        RGB_gt = np.loadtxt(seq_path + '/init.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/init.txt', delimiter=',')

    elif set_type == 'DroneT':
            RGB_img_list = sorted([seq_path + '/rgb/' + p for p in os.listdir(seq_path + '/rgb') if
                                   os.path.splitext(p)[1] == '.jpg'])
            T_img_list = sorted([seq_path + '/ir/' + p for p in os.listdir(seq_path + '/ir') if
                                 os.path.splitext(p)[1] == '.jpg'])

            RGB_gt = np.loadtxt(seq_path + '/rgb.txt', delimiter=',')
            T_gt = np.loadtxt(seq_path + '/ir.txt', delimiter=',')

    elif set_type == 'GTOT':
        RGB_img_list = sorted([seq_path + '/v/' + p for p in os.listdir(seq_path + '/v') if os.path.splitext(p)[1] == '.jpg' or os.path.splitext(p)[1] == '.png' or os.path.splitext(p)[1] == '.bmp'])
        T_img_list = sorted([seq_path + '/i/' + p for p in os.listdir(seq_path + '/i') if os.path.splitext(p)[1] == '.jpg' or os.path.splitext(p)[1] == '.png' or os.path.splitext(p)[1] == '.bmp'])

        RGB_gt = np.loadtxt(seq_path + '/groundTruth_v.txt', delimiter=' ')
        T_gt = np.loadtxt(seq_path + '/groundTruth_i.txt', delimiter=' ')

        x_min = np.min(RGB_gt[:,[0,2]],axis=1)[:,None]
        y_min = np.min(RGB_gt[:,[1,3]],axis=1)[:,None]
        x_max = np.max(RGB_gt[:,[0,2]],axis=1)[:,None]
        y_max = np.max(RGB_gt[:,[1,3]],axis=1)[:,None]
        RGB_gt = np.concatenate((x_min, y_min, x_max-x_min, y_max-y_min),axis=1)

        x_min = np.min(T_gt[:,[0,2]],axis=1)[:,None]
        y_min = np.min(T_gt[:,[1,3]],axis=1)[:,None]
        x_max = np.max(T_gt[:,[0,2]],axis=1)[:,None]
        y_max = np.max(T_gt[:,[1,3]],axis=1)[:,None]
        T_gt = np.concatenate((x_min, y_min, x_max-x_min, y_max-y_min),axis=1)
    
    elif set_type == 'LasHeR':
        RGB_img_list = sorted([seq_path + '/visible/' + p for p in os.listdir(seq_path + '/visible') if p.endswith(".jpg")])
        T_img_list = sorted([seq_path + '/infrared/' + p for p in os.listdir(seq_path + '/infrared') if p.endswith(".jpg")])

        RGB_gt = np.loadtxt(seq_path + '/visible.txt', delimiter=',')
        T_gt = np.loadtxt(seq_path + '/infrared.txt', delimiter=',')

    elif 'VTUAV' in set_type:
        RGB_img_list = sorted([seq_path + '/rgb/' + p for p in os.listdir(seq_path + '/rgb') if p.endswith(".jpg")])
        T_img_list = sorted([seq_path + '/ir/' + p for p in os.listdir(seq_path + '/ir') if p.endswith(".jpg")])

        RGB_gt = np.loadtxt(seq_path + '/rgb.txt', delimiter=' ')
        T_gt = np.loadtxt(seq_path + '/ir.txt', delimiter=' ')

    return RGB_img_list, T_img_list, RGB_gt, T_gt


def run_sequence(seq_name, seq_home, dataset_name, yaml_name, num_gpu=1, epoch=30,
                 debug=0, script_name='bat', *, checkpoint=None, device='auto',
                 results_dir=None, max_frames=None, cpu_threads=1):
    if script_name != 'bat':
        raise ValueError(f'Unsupported tracker: {script_name}')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        worker_name = multiprocessing.current_process().name
        worker_index = 0 if worker_name == 'MainProcess' else int(worker_name.rsplit('-', 1)[-1]) - 1
        device = f'cuda:{worker_index % num_gpu}'
    torch.set_num_threads(cpu_threads)

    if results_dir is None:
        run_name = f'{yaml_name}{epoch}'
        if max_frames is not None:
            run_name += f'_first{max_frames}'
        results_dir = PROJECT / 'RGBT_workspace' / 'results' / dataset_name / run_name
    save_path = Path(results_dir) / f'{seq_name}.txt'
    if save_path.is_file():
        print(f'Skipping existing result: {save_path}', flush=True)
        return

    rgb_files, tir_files, rgb_gt, _ = genConfig(Path(seq_home) / seq_name, dataset_name)
    if len(rgb_files) != len(tir_files) or not rgb_files:
        raise ValueError(f'{seq_name}: expected matching RGB and thermal frame counts, '
                         f'found {len(rgb_files)} and {len(tir_files)}')
    rgb_files, tir_files = rgb_files[:max_frames], tir_files[:max_frames]
    first_box = np.atleast_2d(rgb_gt)[0]
    if first_box.shape != (4,) or not np.isfinite(first_box).all() or (first_box[2:] <= 0).any():
        raise ValueError(f'{seq_name}: invalid initial bounding box {first_box}')

    params = parameters(yaml_name, epoch, checkpoint=checkpoint, device=device)
    if not Path(params.checkpoint).is_file():
        raise FileNotFoundError(f'Checkpoint not found: {params.checkpoint}')
    if yaml_name == 'rgbt' and dataset_name == 'LasHeR':
        params.template_update_interval = 10
        params.template_update_score_threshold = 0.65
    tracker = BATTrack(params)
    print(f'{seq_name}: {len(rgb_files)} frames on {device}, {Path(params.checkpoint).name}', flush=True)
    start = time.perf_counter()
    result = np.empty((len(rgb_files), 4), dtype=np.float64)
    result[0] = first_box
    with torch.inference_mode():
        tracker.initialize(get_frame(rgb_files[0], tir_files[0]),
                           {'init_bbox': first_box.astype(np.float32).tolist()})
        for frame, (visible, infrared) in enumerate(zip(rgb_files[1:], tir_files[1:]), start=1):
            result[frame] = tracker.track(get_frame(visible, infrared))['target_bbox']
    if not np.isfinite(result).all():
        raise ValueError(f'{seq_name}: tracker returned a non-finite bounding box')
    if not debug:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=save_path.parent)
        pending_path = Path(name)
        try:
            with os.fdopen(descriptor, 'w') as output:
                np.savetxt(output, result)
            pending_path.replace(save_path)
        finally:
            pending_path.unlink(missing_ok=True)
    print(f'{seq_name}: {(len(result)-1)/(time.perf_counter()-start):.2f} FPS', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Track paired visible and thermal sequences.')
    parser.add_argument('--script_name', choices=['bat'], default='bat')
    parser.add_argument('--yaml_name', default='rgbt', help='Use rgbt for 256 or rgbt_192_384 for 384')
    parser.add_argument('--dataset_name', required=True,
                        choices=['GTOT', 'RGBT210', 'RGBT234', 'DroneT', 'LasHeR', 'VTUAVLT'])
    parser.add_argument('--dataset_root', type=Path, help='Directory containing sequence folders')
    parser.add_argument('--results_dir', type=Path, help='Directory for predicted boxes')
    parser.add_argument('--checkpoint', type=Path, help='Path to a project checkpoint')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--threads', type=int, default=1, help='Number of sequence workers')
    parser.add_argument('--cpu_threads', type=int, default=4, help='CPU threads per worker')
    parser.add_argument('--num_gpus', type=int, default=None)
    parser.add_argument('--epoch', type=int, help='Override the dataset default checkpoint epoch')
    parser.add_argument('--mode', choices=['sequential', 'parallel'], default='parallel')
    parser.add_argument('--debug', type=int, default=0, help='Run without writing prediction files')
    parser.add_argument('--video', help='Run one named sequence')
    parser.add_argument('--max_frames', type=int, help='Limit each sequence to the first N frame pairs')
    args = parser.parse_args()

    if args.threads < 1 or args.cpu_threads < 1 or (args.max_frames is not None and args.max_frames < 1):
        parser.error('--threads, --cpu_threads and --max_frames must be positive')
    dataset_name = args.dataset_name
    available_gpus = torch.cuda.device_count()
    device = ('cuda' if available_gpus else 'cpu') if args.device == 'auto' else args.device
    num_gpus = available_gpus if args.num_gpus is None else args.num_gpus
    if device == 'cuda' and not 1 <= num_gpus <= available_gpus:
        parser.error(f'CUDA requested with {num_gpus} GPUs, but only {available_gpus} are available')

    local_root = PROJECT / 'data' / dataset_name
    legacy_roots = {'DroneT': Path('/data/DroneT'),
                    'VTUAVLT': Path('/data/VTUAV/test/long-term')}
    seq_home = args.dataset_root or local_root
    if args.dataset_root is None and not local_root.is_dir() and os.name != 'nt':
        seq_home = legacy_roots.get(dataset_name, Path('/data') / dataset_name)
    seq_home = seq_home.expanduser().resolve()
    if not seq_home.is_dir():
        parser.error(f'Dataset directory does not exist: {seq_home}. Set --dataset_root.')
    if args.video:
        seq_list = [args.video]
    elif dataset_name == 'LasHeR':
        seq_list = sorted(LASHER_SEQUENCES)
    elif dataset_name == 'VTUAVLT':
        seq_list = (seq_home / 'VTUAV-LT.txt').read_text(encoding='utf-8').splitlines()
    else:
        seq_list = sorted(path.name for path in seq_home.iterdir() if path.is_dir())
    if not seq_list:
        parser.error(f'No sequences were found in {seq_home}')
    missing = [name for name in seq_list if not (seq_home / name).is_dir()]
    if missing:
        parser.error(f'Missing sequence directories in {seq_home}: {", ".join(missing[:5])}')

    epoch = args.epoch
    if epoch is None:
        best_epochs = {'rgbt': {'LasHeR': 30, 'RGBT234': 20},
                       'rgbt_192_384': {'LasHeR': 26, 'RGBT234': 17}}
        epoch = best_epochs.get(args.yaml_name, {}).get(dataset_name, 30)
    settings = parameters(args.yaml_name, epoch, checkpoint=args.checkpoint, device=device)
    if not Path(settings.checkpoint).is_file():
        parser.error(f'Checkpoint not found: {settings.checkpoint}. Set --checkpoint or --epoch.')
    run = partial(run_sequence, seq_home=seq_home, dataset_name=dataset_name, yaml_name=args.yaml_name,
                  num_gpu=num_gpus, epoch=epoch, debug=args.debug, script_name=args.script_name,
                  checkpoint=settings.checkpoint, device=device, results_dir=args.results_dir,
                  max_frames=args.max_frames, cpu_threads=args.cpu_threads)
    if args.mode == 'parallel' and args.threads > 1 and len(seq_list) > 1:
        with multiprocessing.get_context('spawn').Pool(processes=args.threads) as pool:
            pool.map(run, seq_list)
    else:
        for seq in seq_list:
            run(seq)


if __name__ == '__main__':
    main()
