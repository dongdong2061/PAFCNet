"""H'=H+sigma*Z, Z~N(0,1); no history-dependent or channel-RMS scaling."""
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
from experiments.rebuttal_dscm_bbox_iou.run_bbox_iou import snapshot, restore, observation
from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.dataset.LasHeR_trainingSet import get_frame

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results_ep30"
DATA = PROJECT / "data/LasHeR"
REQUESTED = ("10runone", "2boys", "1blackteacher")
REFERENCE = PROJECT/"RGBT_workspace/results/LasHeR_79.8/rgbt30_79.8"
POOL = sorted(p.stem for p in REFERENCE.glob("*.txt") if p.stem not in REQUESTED)
RANDOM_SEQUENCES = tuple(random.Random(20261028).sample(POOL, 7))
SEQUENCES = REQUESTED + RANDOM_SEQUENCES
LEVELS = (("weak", 1.0), ("medium", 5.0), ("strong", 10.0))
SEED = 20261027
HORIZON = 10


def files_and_gt(name):
    folder = DATA / name
    rgb = sorted(p for p in (folder / "visible").iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp"))
    tir = sorted(p for p in (folder / "infrared").iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp"))
    gt = np.loadtxt(str(folder / "visible.txt"), delimiter=",", ndmin=2)
    assert len(rgb) == len(tir) and len(gt) >= len(rgb), (name, len(rgb), len(tir), len(gt))
    assert gt.shape[1] == 4
    return rgb, tir, gt


def gaussian_direction(name, modality, history):
    digest = hashlib.sha256(("%d:%s:%s:all64" % (SEED, name, modality)).encode()).digest()
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
    direction = torch.randn(tuple(history.shape), generator=rng, dtype=torch.float32).to(
        device=history.device, dtype=history.dtype)
    return direction, {
        "history_norm": float(torch.linalg.vector_norm(history)),
        "unit_noise_norm": float(torch.linalg.vector_norm(direction)),
        "unit_noise_sample_mean": float(direction.mean()),
        "unit_noise_sample_std": float(direction.std(unbiased=False)),
        "history_global_rms": float(history.float().pow(2).mean().sqrt()),
        "unit_noise_sha256": hashlib.sha256(direction.cpu().numpy().tobytes()).hexdigest(),
        "tokens": int(history.shape[1]), "channels": int(history.shape[2]),
    }


def run_one(tracker, name):
    output = OUTPUT / (name + ".json")
    if output.exists():
        print("skip " + name, flush=True)
        return
    rgb, tir, gt = files_and_gt(name)
    injection = min(len(rgb) // 2, len(rgb) - HORIZON)
    start = time.time()
    tracker.initialize(get_frame(str(rgb[0]), str(tir[0])), {"init_bbox": gt[0].tolist()})
    for i in range(1, injection):
        tracker.track(get_frame(str(rgb[i]), str(tir[i])))
    saved = snapshot(tracker)
    before = observation(injection-1, tracker.state, None, gt[injection-1])
    directions, meta = {}, {}
    for modality, field in (("RGB", "state"), ("TIR", "statei")):
        directions[field], meta[modality] = gaussian_direction(
            name, modality, getattr(tracker.network, field)["history_prompt"])
    windows = [get_frame(str(rgb[i]), str(tir[i])) for i in range(injection, injection+HORIZON)]
    calibrator = tracker.network.backbone.adap_st_branch.calibrator
    original = calibrator.forward
    specifications = [("clean_on", "clean", 0., True), ("clean_off", "clean", 0., False)]
    for level, sigma in LEVELS:
        specifications.extend([(level+"_off", level, sigma, False), (level+"_on", level, sigma, True)])
    arms = {}
    try:
        for key, level, sigma, calibration in specifications:
            restore(tracker, saved)
            calibrator.forward = original if calibration else (lambda x, gamma, beta: x)
            if sigma:
                for field, direction in directions.items():
                    getattr(tracker.network, field)["history_prompt"] += sigma * direction
            curve = [dict(before, relative_frame=0)]
            for k, image in enumerate(windows, start=1):
                out = tracker.track(image)
                curve.append(dict(observation(injection+k-1, out["target_bbox"], out["best_score"],
                                              gt[injection+k-1]), relative_frame=k))
            arms[key] = {"level": level, "sigma": sigma, "calibration": calibration, "curve": curve}
            print("%s %s IoU@1/5/10=%s" % (name, key, [curve[k]["iou"] for k in (1,5,10)]), flush=True)
        restore(tracker, saved)
        calibrator.forward = original
        repeat = tracker.track(windows[0])
        error = float(np.max(np.abs(np.asarray(repeat["target_bbox"]) -
                                   np.asarray(arms["clean_on"]["curve"][1]["bbox_xywh"]))))
        assert error < 1e-5
    finally:
        calibrator.forward = original
    record = {
        "sequence": name, "frames": len(rgb), "epoch": 30, "search_size": 256, "template_size": 128,
        "injection_index_zero_based": injection, "seed": SEED, "horizon": HORIZON,
        "noise": meta, "noise_tokens_per_modality": 64, "noise_modalities": ["RGB", "TIR"],
        "noise_rule": "H_noisy=H+sigma*Z; Z_ij iid N(0,1); fixed Z across strengths/on-off; no RMS scaling",
        "noise_distribution": "standard_normal_sample_scaled_by_absolute_sigma",
        "levels": LEVELS, "arms": arms, "restore_bbox_error_max": error,
        "gt_source": str(DATA / name / "visible.txt"),
        "iou_convention": "rgbt.utils.IoU with unrounded predictions and original visible GT",
        "template_update_interval": 5, "template_update_score": 0.6, "tptu": False,
        "tracking": "free-running after one shared clean midpoint snapshot",
        "elapsed_seconds": time.time()-start,
    }
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({k:v.cpu() for k,v in directions.items()}, OUTPUT / (name+"_unit_noise.pt"))
    print("done %s sec=%.1f" % (name, record["elapsed_seconds"]), flush=True)


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in SEQUENCES:
        rgb, _, gt = files_and_gt(name)
        print("preflight %s frames=%d GT=%d" % (name, len(rgb), len(gt)), flush=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    manifest = {
        "sequences": SEQUENCES, "levels": LEVELS, "seed": SEED,
        "epoch": 30, "physical_gpu": 1, "noise_tokens_per_modality": 64,
        "noise_modalities": ["RGB", "TIR"], "horizon": HORIZON,
        "injection": "one shot at midpoint, before the first plotted post-injection frame",
        "comparison": ["clean_on", "noisy_off", "noisy_on"],
        "additional_control": "clean_off",
        "noise_rule": "H_noisy=H+sigma*Z, Z iid N(0,1), no RMS scaling",
        "noise_distribution": "standard_normal_sample_scaled_by_absolute_sigma",
        "sigma_units": "absolute token feature units",
        "output_filename": "DSCM_高斯噪声_1_5_10_IoU.xlsx",
        "requested_sequences": REQUESTED, "random_sequences": RANDOM_SEQUENCES,
        "sampling_seed": 20261028, "sampling_pool_size": len(POOL),
        "qualitative_rule": "clean_on>noisy_on>noisy_off; clean_on>=0.5; noisy_off<clean_off; positive paired noise interaction",
        "candidate_frames": "all post-injection frames 1..10 at sigma 1,5,10; all candidates retained",
    }
    (HERE / "protocol.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    params = parameters("rgbt", 30)
    params.checkpoint = str(PROJECT / "output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar")
    params.enable_tptu = False
    assert params.search_size == 256 and params.template_size == 128
    tracker = BATTrack(params)
    with torch.no_grad():
        for name in SEQUENCES:
            run_one(tracker, name)


if __name__ == "__main__":
    main()
