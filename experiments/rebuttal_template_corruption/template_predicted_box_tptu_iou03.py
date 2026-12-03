"""LasHeR one-shot low-confidence predicted-template update for BATTrack.

Run from the ostrack_rgbt_INR project root with CUDA_VISIBLE_DEVICES=0.
The unmodified tracker implements all ordinary template-update decisions.  In
the intervention arm only, its dynamic template is forcibly updated once,
immediately after the first frame with best_score < 0.4, using that frame's
predicted bounding box crop.  It affects the next frame and remains until the
tracker performs a later normal update.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.data.processing_utils import sample_target
from lib.train.dataset.LasHeR_trainingSet import get_frame


DATA = PROJECT / "data" / "LasHeR"
RESULTS = Path(__file__).resolve().parent / "results_predicted_box_tptu_iou03"


def sequence_data(name):
    folder = DATA / name
    rgb = sorted((folder / "visible").glob("*.jpg"))
    tir = sorted((folder / "infrared").glob("*.jpg"))
    gt = np.loadtxt(str(folder / "visible.txt"), delimiter=",", ndmin=2)
    if not rgb or len(rgb) != len(tir) or len(gt) < 1:
        raise ValueError("missing frames or initialization box: %s" % name)
    return rgb, tir, gt


def box_iou_xywh(a, b):
    ax1, ay1, aw, ah = map(float, a)
    bx1, by1, bw, bh = map(float, b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def run_one(tracker, name, epoch, mode):
    output = RESULTS / ("ep%02d" % epoch) / mode
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / (name + ".txt")
    event_path = output / (name + ".json")
    if result_path.exists() and event_path.exists():
        return "skip %s %s %s" % (epoch, mode, name)

    rgb, tir, gt = sequence_data(name)
    result = np.zeros((len(rgb), 4), dtype=float)
    result[0] = gt[0]
    injected = False
    injection = None
    started = time.time()
    for index, (rgb_path, tir_path) in enumerate(zip(rgb, tir)):
        image = get_frame(str(rgb_path), str(tir_path))
        if index == 0:
            tracker.initialize(image, {"init_bbox": gt[0].tolist()})
            assert tracker.enable_tptu is True
            assert tracker.tptu_verify_iou_threshold == 0.3
            assert tracker.interval == 5 and tracker.threshold_score == 0.6
            continue
        output_frame = tracker.track(image)
        result[index] = output_frame["target_bbox"]
        score = float(output_frame["best_score"])
        if mode == "corrupt" and not injected and score < 0.4:
            bbox = list(output_frame["target_bbox"])
            patch, _, _ = sample_target(
                image, bbox, tracker.params.template_factor,
                output_sz=tracker.params.template_size,
            )
            tracker.last_template = tracker.preprocessor.process(patch)
            injected = True
            injection = {"frame_index_zero_based": index, "score": score,
                         "predicted_bbox_xywh": bbox,
                         "visible_gt_iou": box_iou_xywh(bbox, gt[index])
                         if index < len(gt) else None}
    np.savetxt(str(result_path), result)
    event = {"sequence": name, "epoch": epoch, "mode": mode,
             "frames": len(rgb), "injection": injection,
             "enable_tptu": tracker.enable_tptu,
             "tptu_verify_iou_threshold": tracker.tptu_verify_iou_threshold,
             "tptu_verify_score_threshold": tracker.tptu_verify_score_threshold,
             "tptu_verify_center_threshold": tracker.tptu_verify_center_threshold,
             "tptu_accept_count": tracker.tptu_accept_count,
             "tptu_reject_count": tracker.tptu_reject_count,
             "elapsed_seconds": time.time() - started}
    event_path.write_text(json.dumps(event, indent=2), encoding="utf-8")
    return "done %s %s %s frames=%s injection=%s seconds=%.1f" % (
        epoch, mode, name, len(rgb), injection, event["elapsed_seconds"])


def worker(args):
    epoch, names, modes = args
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(0)
    params = parameters("rgbt", epoch)
    assert params.search_size == 256 and params.template_size == 128
    params.checkpoint = str(PROJECT / "output" / "checkpoints" / "train" /
                            "bat" / "rgbt" / ("BATrack_ep%04d.pth.tar" % epoch))
    params.enable_tptu = True
    params.tptu_verify_iou_threshold = 0.3
    tracker = BATTrack(params)
    tracker.tptu_verify_iou_threshold = 0.3
    print("worker pid=%d epoch=%d checkpoint=%s torch_threads=%d "
          "enable_tptu=True tptu_verify_iou_threshold=0.3 modes=%s" %
          (os.getpid(), epoch, params.checkpoint, torch.get_num_threads(), modes),
          flush=True)
    for name in names:
        for mode in modes:
            print(run_one(tracker, name, epoch, mode), flush=True)
    return len(names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", nargs="+", type=int, default=[28, 29, 30])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--video", default="")
    parser.add_argument("--modes", nargs="+", choices=("baseline", "corrupt"),
                        default=["baseline", "corrupt"])
    args = parser.parse_args()
    assert args.threads in (1, 2)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    reference = PROJECT / "RGBT_workspace" / "results" / "LasHeR" / "rgbt30"
    names = sorted(p.stem for p in reference.glob("*.txt"))
    assert len(names) == 245, len(names)
    if args.video:
        assert args.video in names
        names = [args.video]
    for epoch in args.epochs:
        chunks = [names[i::args.threads] for i in range(args.threads)]
        with mp.get_context("spawn").Pool(args.threads) as pool:
            print("epoch %d: %d sequences, %d workers, %s" %
                  (epoch, len(names), args.threads, args.modes), flush=True)
            pool.map(worker, [(epoch, chunk, args.modes) for chunk in chunks if chunk])


if __name__ == "__main__":
    main()
