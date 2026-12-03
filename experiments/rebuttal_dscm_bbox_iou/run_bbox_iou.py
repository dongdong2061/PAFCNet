"""Three randomly selected LasHeR sequences: clean/on, noisy/off, noisy/on.

All arms fork from one clean midpoint snapshot and then track independently.
Historical noise is injected once into both modalities; no model weights change.
"""
import copy
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.dataset.LasHeR_trainingSet import get_frame
from rgbt import LasHeR
from rgbt.utils import IoU

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results_ep30"
REFERENCE = PROJECT / "RGBT_workspace/results/LasHeR_79.8/rgbt30_79.8"
DATA = PROJECT / "data/LasHeR"
SEED = 20261026
HORIZON = 10
MODES = ("clean_on", "noisy_off", "noisy_on")
NETWORK_FIELDS = ("state", "statei", "dynamic_template", "last_template", "init_tokens", "seq_name")


def snapshot(tracker):
    return {
        "tracker": copy.deepcopy({k: v for k, v in tracker.__dict__.items() if k != "network"}),
        "network": {k: copy.deepcopy(getattr(tracker.network, k)) for k in NETWORK_FIELDS},
        "rng": (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                torch.cuda.get_rng_state()),
    }


def restore(tracker, saved):
    network = tracker.network
    tracker.__dict__.clear()
    tracker.__dict__.update(copy.deepcopy(saved["tracker"]))
    tracker.network = network
    for key, value in saved["network"].items():
        setattr(network, key, copy.deepcopy(value))
    random.setstate(saved["rng"][0])
    np.random.set_state(saved["rng"][1])
    torch.set_rng_state(saved["rng"][2])
    torch.cuda.set_rng_state(saved["rng"][3])


def make_noise(name, modality, h):
    seed = int.from_bytes(hashlib.sha256(
        (str(SEED) + ":" + name + ":" + modality).encode()).digest()[:8], "little") % (2**63)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)
    indices = torch.randperm(64, generator=rng)[:16]
    rms = h.float().pow(2).mean((0, 1)).sqrt().cpu()
    noise = torch.zeros_like(h)
    noise[:, indices, :] = (
        0.5 * torch.randn((1, 16, h.shape[2]), generator=rng) * rms[None, None, :]
    ).to(device=h.device, dtype=h.dtype)
    return noise, {
        "indices": indices.tolist(), "rms_scale": 0.5,
        "norm": torch.linalg.vector_norm(noise).item(),
        "sha256": hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest(),
    }


def observation(frame, bbox, score, gt):
    valid = bool(np.isfinite(gt).all() and not (gt <= 0).any())
    return {
        "frame_index_zero_based": frame, "bbox_xywh": [float(x) for x in bbox],
        "score": None if score is None else float(score),
        "gt_xywh": [float(x) for x in gt], "gt_valid": valid,
        "iou": float(IoU(np.asarray(bbox), gt)) if valid else None,
        "iou_rounded_prediction": float(IoU(np.round(bbox), gt)) if valid else None,
    }


def run_sequence(tracker, dataset, name):
    target = OUTPUT / (name + ".json")
    if target.exists():
        print("skip " + name, flush=True)
        return
    rgb = sorted((DATA / name / "visible").glob("*.jpg"))
    tir = sorted((DATA / name / "infrared").glob("*.jpg"))
    loaded_gt = dataset[name]
    gt = np.asarray(loaded_gt["visible"] if isinstance(loaded_gt, dict) else loaded_gt, dtype=float)
    assert len(rgb) == len(tir) and len(gt) >= len(rgb), (name, len(rgb), len(tir), len(gt))
    local_gt = np.loadtxt(str(DATA / name / "visible.txt"), delimiter=",", ndmin=2)
    injection = min(len(rgb) // 2, len(rgb) - HORIZON)
    start = time.time()
    tracker.initialize(get_frame(str(rgb[0]), str(tir[0])), {"init_bbox": local_gt[0].tolist()})
    for index in range(1, injection):
        tracker.track(get_frame(str(rgb[index]), str(tir[index])))
        if index % 500 == 0:
            print("warmup %s %d/%d" % (name, index, injection - 1), flush=True)
    saved = snapshot(tracker)
    preceding = observation(injection - 1, tracker.state, None, gt[injection - 1])
    assert tracker.frame_id == injection - 1
    noises, noise_metadata = {}, {}
    for modality, key in (("RGB", "state"), ("TIR", "statei")):
        h = getattr(tracker.network, key)["history_prompt"]
        assert tuple(h.shape) == (1, 64, 768), tuple(h.shape)
        noises[key], noise_metadata[modality] = make_noise(name, modality, h)
    window = [get_frame(str(rgb[i]), str(tir[i])) for i in range(injection, injection + HORIZON)]
    calibrator = tracker.network.backbone.adap_st_branch.calibrator
    original_forward = calibrator.forward
    arms = {}
    try:
        for mode in MODES:
            restore(tracker, saved)
            calibrator.forward = (lambda x, gamma, beta: x) if mode == "noisy_off" else original_forward
            if mode.startswith("noisy"):
                for key, noise in noises.items():
                    getattr(tracker.network, key)["history_prompt"] += noise
            curve = [dict(preceding, relative_frame=0)]
            for k, image in enumerate(window, 1):
                out = tracker.track(image)
                curve.append(dict(observation(injection + k - 1, out["target_bbox"],
                                              out["best_score"], gt[injection + k - 1]),
                                  relative_frame=k))
            arms[mode] = curve
            print("%s %s IoU@1/5/10=%s" % (
                name, mode, [curve[k]["iou"] for k in (1, 5, 10)]), flush=True)
        restore(tracker, saved)
        calibrator.forward = original_forward
        repeat = tracker.track(window[0])
        restore_error = float(np.max(np.abs(
            np.asarray(repeat["target_bbox"]) - np.asarray(arms["clean_on"][1]["bbox_xywh"]))))
        assert restore_error < 1e-5, restore_error
    finally:
        calibrator.forward = original_forward
    torch.save({key: val.cpu() for key, val in noises.items()}, OUTPUT / (name + "_noise.pt"))
    record = {
        "sequence": name, "frames": len(rgb), "injection_index_zero_based": injection,
        "seed": SEED, "noise": noise_metadata, "horizon": HORIZON,
        "clean_snapshot_restore_bbox_error_max": restore_error,
        "ground_truth_source": str(Path(dataset.gt_path) / (name + ".txt")),
        "iou_convention": "rgbt.utils.IoU, unrounded prediction; rounded prediction also saved",
        "calibration_off_scope": "channel calibrator only, from injection through horizon",
        "clean_group_calibration": "on",
        "tracking_protocol": "independent free-running crops and normal template updates after fork",
        "template_update_interval": 5, "template_update_score": 0.6, "tptu": False,
        "search_size": 256, "template_size": 128, "epoch": 30,
        "arms": arms, "elapsed_seconds": time.time() - start,
    }
    target.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("done %s seconds=%.1f" % (name, record["elapsed_seconds"]), flush=True)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    names = sorted(p.stem for p in REFERENCE.glob("*.txt"))
    assert len(names) == 245
    selected = random.Random(SEED).sample(names, 3)
    manifest = {
        "seed": SEED, "sampling": "Python random.sample, three from sorted 245 test sequence names",
        "selected": selected, "noise_scale_channel_rms": 0.5, "noise_tokens_per_modality": 16,
        "noise_modalities": ["RGB", "TIR"], "injection": "once at sequence midpoint",
        "modes": MODES, "gpu_physical_index": 1, "epoch": 30,
    }
    (HERE / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("SELECTION " + json.dumps(manifest), flush=True)
    params = parameters("rgbt", 30)
    params.checkpoint = str(PROJECT / "output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar")
    params.enable_tptu = False
    assert params.search_size == 256 and params.template_size == 128
    tracker = BATTrack(params)
    dataset = LasHeR()
    with torch.no_grad():
        for name in selected:
            run_sequence(tracker, dataset, name)


if __name__ == "__main__":
    main()
