import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from lib.test.evaluation import get_dataset
from lib.test.evaluation.data import Sequence_RGBT
from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.data.processing_utils import sample_target
from lib.train.dataset import LasHeR_trainingSet


INTERVAL = 20
LAYERS = ((10, 0), (12, 2))
MODALITIES = (('rgb', 'w_r'), ('tir', 'w_t'))
TOKEN_PIXELS = 32


def read_image(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Cannot read frame {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_pair(rgb_path, tir_path):
    rgb = read_image(rgb_path)
    tir = read_image(tir_path)
    rgb_height, rgb_width = rgb.shape[:2]
    tir_height, tir_width = tir.shape[:2]
    sx, sy = tir_width / rgb_width, tir_height / rgb_height
    if rgb.shape != tir.shape:
        rgb = cv2.resize(rgb, (tir_width, tir_height), interpolation=cv2.INTER_AREA)
    return np.concatenate((rgb, tir), axis=2), np.array([sx, sy, sx, sy])


def read_boxes(path):
    with path.open(encoding='utf-8-sig') as source:
        boxes = np.loadtxt((line.replace(',', ' ') for line in source), ndmin=2)
    if boxes.shape[1] == 8:
        points = boxes.reshape(-1, 4, 2)
        top_left = points.min(axis=1)
        boxes = np.concatenate((top_left, points.max(axis=1) - top_left), axis=1)
    if boxes.shape[1] != 4:
        raise ValueError(f'Unexpected bbox dimensions in {path}: {boxes.shape}')
    return boxes


def search_geometry(crop_box, search_factor, search_size):
    x, y, width, height = crop_box
    side = math.ceil(math.sqrt(width * height) * search_factor)
    if side < 1:
        raise ValueError(f'Tracker returned an invalid crop bbox: {crop_box}')
    origin = (round(x + 0.5 * width - 0.5 * side), round(y + 0.5 * height - 0.5 * side))
    return origin, search_size / side


def bbox_slice(box, origin, resize, search_size, image_shape):
    x, y, width, height = box
    if not np.isfinite(box).all() or width <= 0 or height <= 0:
        return None
    image_height, image_width = image_shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(x + width, image_width), min(y + height, image_height)
    if not (left < right and top < bottom):
        return None
    left, top, right, bottom = (
        max(0, math.floor((left - origin[0]) * resize)),
        max(0, math.floor((top - origin[1]) * resize)),
        min(search_size, math.ceil((right - origin[0]) * resize)),
        min(search_size, math.ceil((bottom - origin[1]) * resize)),
    )
    if not (left < right and top < bottom):
        return None
    return slice(top, bottom), slice(left, right)


def bbox_weights(value, region, search_size, stride):
    side = search_size // stride
    if value.ndim != 2 or value.shape[0] != 1 or value.shape[1] != side * side:
        raise ValueError(f'Expected one full {side}×{side} weight grid, got {tuple(value.shape)}')
    if region is None:
        return None
    grid = value[0].detach().float().cpu().numpy().reshape(side, side)
    if not np.isfinite(grid).all() or grid.min() < 0 or grid.max() > 1:
        raise ValueError('Fusion weights must be finite Sigmoid outputs in [0, 1]')
    rows, columns = region
    return grid[rows.start // stride:(rows.stop + stride - 1) // stride,
                columns.start // stride:(columns.stop + stride - 1) // stride]


def frame_outputs(directory, frame):
    return [(directory / f'{frame:06d}_layer{layer}_{modality}.png', index, key, column)
            for layer, index in LAYERS for column, (modality, key) in enumerate(MODALITIES)]


def crop_outputs(directory, frame):
    return [directory / f'{frame:06d}_bbox_{modality}.png' for modality, _ in MODALITIES]


def save_image(output, image):
    temp = output.with_name(f'.{output.stem}.{os.getpid()}.png')
    try:
        if not cv2.imwrite(str(temp), image):
            raise OSError(f'Cannot write {temp}')
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def save_heatmap(output, patch):
    colors = cv2.applyColorMap(np.rint(patch * 255).astype(np.uint8), cv2.COLORMAP_JET)
    save_image(output, colors.repeat(TOKEN_PIXELS, axis=0).repeat(TOKEN_PIXELS, axis=1))


def training_sequence(directory):
    extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    frames = [sorted(str(path) for path in (directory / modality).iterdir()
                     if path.is_file() and path.suffix.lower() in extensions)
              for modality in ('visible', 'infrared')]
    count = len(frames[0])
    if count < INTERVAL or count != len(frames[1]):
        raise ValueError('Too few frames or unmatched RGB/TIR frame counts')
    annotations = [read_boxes(directory / filename) for filename in ('init.txt', 'visible.txt', 'infrared.txt')]
    initial_box = annotations[0][0]
    if min(len(annotations[1]), len(annotations[2])) < count or not np.isfinite(initial_box).all() or min(initial_box[2:]) <= 0:
        raise ValueError('Missing modal annotations or invalid initial bounding box')
    return Sequence_RGBT(directory.name, *frames, 'lasher', annotations[0])


def sample_training_sequences(data_root, output, count, seed):
    training_names = sorted(set(LasHeR_trainingSet(root=str(data_root)).sequence_list))
    manifest = output / 'sequence_manifest.json'
    if manifest.is_file():
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        if saved['seed'] != seed or len(saved['sequences']) != count:
            raise ValueError(f'Existing manifest has a different selection: {manifest}')
        return [training_sequence(data_root / item['name']) for item in saved['sequences']]

    chosen = []
    for name in random.Random(seed).sample(training_names, len(training_names)):
        try:
            sequence = training_sequence(data_root / name)
        except (OSError, ValueError, IndexError) as error:
            print(f'EXCLUDE {name}: {error}', flush=True)
            continue
        chosen.append(sequence)
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f'Only {len(chosen)} eligible training sequences for requested sample of {count}')
    output.mkdir(exist_ok=True, parents=True)
    data = {'split': 'LasHeR_train', 'seed': seed, 'interval': INTERVAL, 'training_pool_size': len(training_names),
            'sequences': [{'name': seq.name, 'frames': len(seq.frames_v)} for seq in chosen]}
    pending = manifest.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    pending.replace(manifest)
    return chosen


def process_sequence(sequence, tracker, output_root, max_frames):
    count = min(len(sequence.frames_v), max_frames or len(sequence.frames_v))
    if not count or len(sequence.frames_v) != len(sequence.frames_i):
        raise ValueError(f'{sequence.name}: RGB and TIR frame counts differ or are empty')
    save_dir = output_root / sequence.name
    sampled_frames = range(INTERVAL, count + 1, INTERVAL)
    expected_weights = [path for frame in sampled_frames for path, *_ in frame_outputs(save_dir, frame)]
    expected_crops = [path for frame in sampled_frames for path in crop_outputs(save_dir, frame)]
    if all(path.is_file() for path in expected_weights + expected_crops):
        print(f'SKIP {sequence.name}: {len(expected_weights)} weights and {len(expected_crops)} bbox crops already present', flush=True)
        return count, len(expected_weights), len(expected_crops)
    source = Path(sequence.frames_v[0]).parent.parent
    rgb_boxes = read_boxes(source / 'visible.txt')
    tir_boxes = read_boxes(source / 'infrared.txt')
    if min(len(rgb_boxes), len(tir_boxes)) < count:
        raise ValueError(f'{sequence.name}: missing bbox annotations for some frames')
    save_dir.mkdir(exist_ok=True, parents=True)
    search_size = tracker.params.search_size
    stride = tracker.cfg.MODEL.BACKBONE.STRIDE
    start = time.monotonic()
    empty_boxes = 0
    first_image, _ = read_pair(sequence.frames_v[0], sequence.frames_i[0])
    tracker.initialize(first_image, sequence.init_info())
    for frame, (rgb_path, tir_path) in enumerate(zip(sequence.frames_v[1:count], sequence.frames_i[1:count]), start=2):
        image, rgb_scale = read_pair(rgb_path, tir_path)
        if frame % INTERVAL:
            tracker.track(image)
            continue
        pending = [(path, index, key, column) for path, index, key, column in frame_outputs(save_dir, frame)
                   if not path.is_file()]
        crops = [(column, path) for column, path in enumerate(crop_outputs(save_dir, frame)) if not path.is_file()]
        if not pending and not crops:
            tracker.track(image)
            continue
        origin, resize = search_geometry(tracker.state, tracker.params.search_factor, search_size)
        regions = [bbox_slice(box, origin, resize, search_size, image.shape)
                   for box in (rgb_boxes[frame - 1] * rgb_scale, tir_boxes[frame - 1])]
        empty_boxes += sum(region is None for region in regions)
        if crops:
            search, _, _ = sample_target(image, tracker.state, tracker.params.search_factor, output_sz=search_size)
            for column, path in crops:
                region = regions[column]
                if region is not None:
                    modal = search[:, :, 3 * column:3 * (column + 1)]
                    save_image(path, cv2.cvtColor(modal[region], cv2.COLOR_RGB2BGR))
        if pending:
            _, weights = tracker.track(image, vis_feat=True)
            for path, index, key, column in pending:
                patch = bbox_weights(weights[key][index], regions[column], search_size, stride)
                if patch is not None:
                    save_heatmap(path, patch)
        else:
            tracker.track(image)
    elapsed = time.monotonic() - start
    images = sum(path.is_file() for path in expected_weights)
    crops = sum(path.is_file() for path in expected_crops)
    print(f'DONE {sequence.name}: {count} frames, {images} weight maps, {crops} bbox crops, '
          f'{empty_boxes} modality boxes outside crop, {elapsed:.1f}s', flush=True)
    return count, images, crops


def main():
    parser = argparse.ArgumentParser(description='Render only per-modality bbox fusion weights for LasHeR.')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--sequence', action='append', help='Process an exact sequence name (repeatable)')
    parser.add_argument('--max-sequences', type=int)
    parser.add_argument('--max-frames', type=int, help='Limit each sequence for a smoke test')
    parser.add_argument('--train-count', type=int, help='Randomly sample this many LasHeR training sequences')
    parser.add_argument('--seed', type=int, default=20261202)
    parser.add_argument('--data-root', type=Path, default=PROJECT / 'data/LasHeR')
    args = parser.parse_args()
    if any(limit is not None and limit <= 0 for limit in (args.max_sequences, args.max_frames, args.train_count)):
        parser.error('Limits must be positive')
    if args.train_count is not None and args.sequence:
        parser.error('Choose a random training sample or exact test sequence names')
    if not torch.cuda.is_available():
        parser.error('Expose one CUDA GPU with CUDA_VISIBLE_DEVICES')
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if torch.cuda.device_count() != 1:
        parser.error('Expose exactly one GPU with CUDA_VISIBLE_DEVICES')
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    print(f'CUDA {os.getenv("CUDA_VISIBLE_DEVICES", "0")} {torch.cuda.get_device_name()} '
          f'free {free_bytes / 1024**2:.0f}/{total_bytes / 1024**2:.0f} MiB', flush=True)
    configuration = parameters('rgbt', 30)
    configuration.debug = 0
    configuration.checkpoint = str(PROJECT / 'output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar')
    if args.train_count is not None:
        dataset = sample_training_sequences(args.data_root, args.output, args.train_count, args.seed)
    else:
        dataset = get_dataset('lasher')
    if args.sequence:
        names = {sequence.name for sequence in dataset}
        missing = sorted(set(args.sequence) - names)
        if missing:
            parser.error(f'Unknown LasHeR sequences: {", ".join(missing)}')
        dataset = [sequence for sequence in dataset if sequence.name in args.sequence]
    dataset = dataset[:args.max_sequences]
    available_frames = sum(min(len(seq.frames_v), args.max_frames or len(seq.frames_v)) for seq in dataset)
    print(f'Starting {len(dataset)} sequence(s), {available_frames} frames; output {args.output}', flush=True)
    tracker = BATTrack(configuration)
    total_frames = total_images = total_crops = 0
    with torch.no_grad():
        for index, sequence in enumerate(dataset, start=1):
            frames, images, crops = process_sequence(sequence, tracker, args.output, args.max_frames)
            total_frames += frames
            total_images += images
            total_crops += crops
            print(f'PROGRESS {index}/{len(dataset)} sequences, {total_frames}/{available_frames} frames', flush=True)
    print(f'COMPLETE {len(dataset)} sequences, {total_frames} frames, {total_images} weight maps, {total_crops} bbox crops, '
          f'peak allocated {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB, '
          f'peak reserved {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB', flush=True)


if __name__ == '__main__':
    main()
