"""Fresh channel-RMS-scaled Gaussian perturbation before every frame for 50 frames."""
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
HORIZON = 50
REPORT_HORIZONS = (10,20,50)


def files_and_gt(name):
    folder = DATA / name
    rgb = sorted(p for p in (folder / "visible").iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp"))
    tir = sorted(p for p in (folder / "infrared").iterdir() if p.suffix.lower() in (".jpg", ".png", ".bmp"))
    gt = np.loadtxt(str(folder / "visible.txt"), delimiter=",", ndmin=2)
    assert len(rgb) == len(tir) and len(gt) >= len(rgb), (name, len(rgb), len(tir), len(gt))
    assert gt.shape[1] == 4
    return rgb, tir, gt


def gaussian_direction(name, modality, history, relative_frame):
    seed_key = "%d:%s:%s:all64" % (SEED, name, modality)
    if relative_frame > 1:
        seed_key += ":frame%d" % relative_frame
    digest = hashlib.sha256(seed_key.encode()).digest()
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
        "relative_frame": relative_frame,
    }


def run_one(tracker, name):
    output = OUTPUT / (name + ".json")
    if output.exists():
        print("skip " + name, flush=True)
        return
    rgb, tir, gt = files_and_gt(name)
    previous_path = PROJECT/'experiments/rebuttal_dscm_continuous_gaussian/results_ep30'/(name+'.json')
    previous = json.loads(previous_path.read_text(encoding='utf-8'))
    injection = previous['injection_index_zero_based']
    assert injection+HORIZON <= len(rgb), (name,injection,len(rgb))
    start = time.time()
    tracker.initialize(get_frame(str(rgb[0]), str(tir[0])), {"init_bbox": gt[0].tolist()})
    for i in range(1, injection):
        tracker.track(get_frame(str(rgb[i]), str(tir[i])))
    saved = snapshot(tracker)
    before = observation(injection-1, tracker.state, None, gt[injection-1])
    directions, meta = {}, {}
    for modality, field in (("RGB", "state"), ("TIR", "statei")):
        history = getattr(tracker.network, field)["history_prompt"]
        assert tuple(history.shape) == (1,64,768)
        samples = [gaussian_direction(name, modality, history, k) for k in range(1,HORIZON+1)]
        directions[field] = [item[0] for item in samples]
        meta[modality] = dict(samples[0][1], per_frame=[item[1] for item in samples])
        assert len({m["unit_noise_sha256"] for m in meta[modality]["per_frame"]}) == HORIZON
    windows = [get_frame(str(rgb[i]), str(tir[i])) for i in range(injection, injection+HORIZON)]
    calibrator = tracker.network.backbone.adap_st_branch.calibrator
    original = calibrator.forward
    specifications = [("clean_on", "clean", 0., True), ("clean_off", "clean", 0., False)]
    for level, sigma in LEVELS:
        specifications.extend([(level+"_off", level, sigma, False), (level+"_on", level, sigma, True)])
    arms, rms_saved = {}, {}
    try:
        for key, level, sigma, calibration in specifications:
            restore(tracker, saved)
            calls = [0]
            def count_calibration(x, gamma, beta):
                calls[0] += 1
                return original(x, gamma, beta) if calibration else x
            calibrator.forward = count_calibration
            curve = [dict(before, relative_frame=0)]
            injections, call_counts = [], []
            scales = {'state': [], 'statei': []}
            for k, image in enumerate(windows, start=1):
                if sigma:
                    event = {"relative_frame": k, "modalities": {}}
                    for modality, field in (("RGB", "state"), ("TIR", "statei")):
                        history = getattr(tracker.network, field)["history_prompt"]
                        direction = directions[field][k-1]
                        assert torch.isfinite(history).all(), (name,key,k,field)
                        rms = history.float().pow(2).mean((0,1),keepdim=True).sqrt()
                        perturbation = sigma * rms.to(history.dtype) * direction
                        scales[field].append(rms.cpu())
                        hnorm = float(torch.linalg.vector_norm(history))
                        enorm = float(torch.linalg.vector_norm(perturbation))
                        history.add_(perturbation)
                        assert torch.isfinite(history).all(), (name,key,k,field)
                        event["modalities"][modality] = {
                            "history_norm_before": hnorm, "added_noise_norm": enorm,
                            "channel_rms_mean": float(rms.mean()),
                            "channel_rms_min": float(rms.min()), "channel_rms_max": float(rms.max()),
                            "channel_rms_sha256": hashlib.sha256(rms.cpu().numpy().tobytes()).hexdigest(),
                            "added_noise_sha256": hashlib.sha256(perturbation.cpu().numpy().tobytes()).hexdigest(),
                            "noise_to_history_norm_ratio": enorm/hnorm if hnorm else None,
                            "unit_noise_sha256": meta[modality]["per_frame"][k-1]["unit_noise_sha256"]}
                    injections.append(event)
                previous_calls = calls[0]
                out = tracker.track(image)
                assert np.isfinite(out['target_bbox']).all(), (name,key,k,out['target_bbox'])
                call_counts.append(calls[0]-previous_calls)
                curve.append(dict(observation(injection+k-1, out["target_bbox"], out["best_score"],
                                              gt[injection+k-1]), relative_frame=k))
            assert call_counts == [2]*HORIZON, call_counts
            assert len(injections) == (HORIZON if sigma else 0)
            arms[key] = {"level": level, "sigma": sigma, "calibration": calibration, "curve": curve,
                         "injections": injections, "calibrator_calls_per_frame": call_counts,
                         "calibration_enabled_calls_per_frame": call_counts if calibration else [0]*HORIZON}
            if sigma:
                rms_saved[key] = {field: torch.stack(items) for field,items in scales.items()}
            print("%s %s IoU@1/10/20/50=%s means10/20/50=%s" %
                  (name,key,[curve[k]['iou'] for k in (1,10,20,50)],
                   [float(np.mean([x['iou'] for x in curve[1:h+1]])) for h in REPORT_HORIZONS]),flush=True)
        restore(tracker, saved)
        calibrator.forward = original
        repeat = tracker.track(windows[0])
        error = float(np.max(np.abs(np.asarray(repeat["target_bbox"]) -
                                   np.asarray(arms["clean_on"]["curve"][1]["bbox_xywh"]))))
        assert error < 1e-5
        clean_error = max(abs(arms[key]['curve'][k]['iou']-previous['arms'][key]['curve'][k]['iou'])
                          for key in ('clean_on','clean_off') for k in range(11))
        assert clean_error < 1e-6, clean_error
    finally:
        calibrator.forward = original
    record = {
        "sequence": name, "frames": len(rgb), "epoch": 30, "search_size": 256, "template_size": 128,
        "injection_index_zero_based": injection, "seed": SEED, "horizon": HORIZON,
        "noise": meta, "noise_tokens_per_modality": 64, "noise_modalities": ["RGB", "TIR"],
        "noise_rule": "H_t_noisy=H_t+alpha*channel_RMS(H_t)*Z_t before each frame t=1..50; Z_t iid N(0,1); independent across frames; paired base Z across strengths/on-off",
        "noise_distribution": "standard_normal_scaled_by_current_arm_channel_rms",
        "rms_definition": "sqrt(mean(H_t**2, dims=(0,1), keepdim=True)); shape=(1,1,768); recomputed on each arm current pre-injection history every frame",
        "pairing_note": "Base Gaussian Z is identical across arms; actual perturbation differs with arm-specific current channel RMS",
        "injection_schedule": "every post-injection frame, 50 consecutive frames",
        "report_horizons": REPORT_HORIZONS,
        "levels": LEVELS, "arms": arms, "restore_bbox_error_max": error,
        "previous_clean_iou_error_max": clean_error,
        "gt_source": str(DATA / name / "visible.txt"),
        "iou_convention": "rgbt.utils.IoU with unrounded predictions and original visible GT",
        "template_update_interval": 5, "template_update_score": 0.6, "tptu": False,
        "tracking": "free-running after one shared clean midpoint snapshot",
        "elapsed_seconds": time.time()-start,
    }
    output.write_text(json.dumps(record, indent=2), encoding="utf-8")
    torch.save({k:torch.stack(v).cpu() for k,v in directions.items()}, OUTPUT / (name+"_unit_noise.pt"))
    torch.save(rms_saved, OUTPUT/(name+'_channel_rms.pt'))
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
        "noise_modalities": ["RGB", "TIR"], "horizon": HORIZON, "report_horizons": REPORT_HORIZONS,
        "injection": "fresh Gaussian noise before every frame for 50 frames; report nested prefixes 10,20,50",
        "comparison": ["clean_on", "noisy_off", "noisy_on"],
        "additional_control": "clean_off",
        "noise_rule": "H_t_noisy=H_t+alpha*channel_RMS(H_t)*Z_t; fresh independent Z_t iid N(0,1); paired base Z across strengths/on-off",
        "noise_distribution": "standard_normal_scaled_by_current_arm_channel_rms",
        "rms_definition": "sqrt(mean(H_t**2, dims=(0,1), keepdim=True)); 768 channelwise values recomputed per arm and per frame",
        "pairing_note": "Identical standard-normal Z tensors; arm-specific RMS can change the actual perturbation",
        "sigma_units": "multiples of current per-channel history RMS; alpha=1,5,10",
        "requested_sequences": REQUESTED, "random_sequences": RANDOM_SEQUENCES,
        "sampling_seed": 20261028, "sampling_pool_size": len(POOL),
        "qualitative_rule": "clean_on>noisy_on>noisy_off; clean_on>=0.5; noisy_off<clean_off; positive paired noise interaction",
        "candidate_frames": "all post-injection frames 1..50 at alpha 1,5,10; all candidates retained; selected curves use full 50-frame records",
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
