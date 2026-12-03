"""Paired history-token perturbation transfer, PAFCNet-256 ep30.

Run from the 56-server project root with CUDA_VISIBLE_DEVICES=1. The full
tracker produces a clean trajectory. Its RGB/TIR branch inputs over a fixed
10-frame window are captured and replayed with identical template/search
tokens. Only one modality's incoming history state is perturbed once.
"""

import argparse
import hashlib
import json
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
from lib.train.dataset.LasHeR_trainingSet import get_frame


DATA = PROJECT / "data" / "LasHeR"
REFERENCE = PROJECT / "RGBT_workspace" / "results" / "LasHeR_79.8" / "rgbt30_79.8"
HERE = Path(__file__).resolve().parent
CHECKPOINT = PROJECT / "output" / "checkpoints" / "train" / "bat" / "rgbt" / "BATrack_ep0030.pth.tar"
HORIZON = 10
K_VALUES = (1, 5, 10)
NOISE_SCALE = 0.5
NOISE_TOKENS = 16
SEED = 20261026


def sequence_files(name):
    folder = DATA / name
    rgb = sorted((folder / "visible").glob("*.jpg"))
    tir = sorted((folder / "infrared").glob("*.jpg"))
    gt = np.loadtxt(str(folder / "visible.txt"), delimiter=",", ndmin=2)
    if len(rgb) != len(tir) or len(gt) < 1:
        raise ValueError("invalid sequence: " + name)
    return rgb, tir, gt


def branch_step(branch, t, td, s, h, calibration):
    gamma, beta = branch.hypernet(t, td)
    if calibration:
        h_cal = branch.calibrator(h, gamma, beta)
    else:
        h_cal = h
    bundle = torch.cat((t, td, h_cal, s), dim=1)
    out, _ = branch.propagator(bundle)
    return out[:, 128:192, :], out[:, 192:448, :], gamma


def noise_for(name, modality, h):
    digest = hashlib.sha256((str(SEED) + ":" + name + ":" + modality).encode()).digest()
    seed = int.from_bytes(digest[:8], "little") % (2 ** 63)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    indices = torch.randperm(h.shape[1], generator=generator)[:NOISE_TOKENS]
    channel_rms = h.float().pow(2).mean((0, 1)).sqrt().cpu()
    z = torch.randn((1, NOISE_TOKENS, h.shape[2]), generator=generator)
    e = torch.zeros_like(h)
    e[:, indices, :] = (NOISE_SCALE * z * channel_rms[None, None, :]).to(h.device, h.dtype)
    return e, indices.tolist()


def replay(branch, frames, name, modality):
    first = frames[0][modality]
    initial_h = first["h_in"]
    e, indices = noise_for(name, modality, initial_h)
    e_norm = torch.linalg.vector_norm(e.float()).item()
    if e_norm <= 0:
        raise ValueError("zero injected noise")
    result = {"modality": modality, "indices": indices, "e_norm": e_norm, "ratios": {}}
    for calibration in (True, False):
        clean_h = initial_h.clone()
        noisy_h = initial_h + e
        key = "on" if calibration else "off"
        result["ratios"][key] = {}
        for k, frame in enumerate(frames, start=1):
            inp = frame[modality]
            clean_h, clean_s, gamma = branch_step(branch, inp["t"], inp["td"], inp["s"], clean_h, calibration)
            noisy_h, noisy_s, _ = branch_step(branch, inp["t"], inp["td"], inp["s"], noisy_h, calibration)
            if k == 1:
                if calibration:
                    max_h = (clean_h - inp["h_out"]).abs().max().item()
                    max_s = (clean_s - inp["s_out"]).abs().max().item()
                    result["replay_error_max"] = max(max_h, max_s)
                    if result["replay_error_max"] > 1e-4:
                        raise AssertionError("branch replay mismatch: " + str(result["replay_error_max"]))
                cal_e = e + gamma[:, None, :] * e if calibration else e
                result["ratios"][key]["R_cal"] = torch.linalg.vector_norm(cal_e.float()).item() / e_norm
            if k in K_VALUES:
                result["ratios"][key][str(k)] = {
                    "R_H": torch.linalg.vector_norm((noisy_h - clean_h).float()).item() / e_norm,
                    "R_S": torch.linalg.vector_norm((noisy_s - clean_s).float()).item() / e_norm,
                }
    return result


def run_one(tracker, name, out_dir, force=False):
    output_path = out_dir / (name + ".json")
    if output_path.exists() and not force:
        return "skip " + name
    rgb, tir, gt = sequence_files(name)
    if len(rgb) <= HORIZON + 2:
        raise ValueError("too short: " + name)
    injection = min(len(rgb) // 2, len(rgb) - HORIZON)
    reference = np.loadtxt(str(REFERENCE / (name + ".txt")), ndmin=2)
    frames = []
    predictions = []
    capture = {"enabled": False, "calls": []}
    branch = tracker.network.backbone.adap_st_branch

    def hook(_module, args, output):
        if not capture["enabled"] or len(capture["calls"]) >= 2:
            return
        t, td, s = (x.detach().clone() for x in args[:3])
        state = args[3] if len(args) > 3 else None
        if state is None:
            raise AssertionError("history is missing at injection")
        capture["calls"].append({
            "t": t, "td": td, "s": s,
            "h_in": state["history_prompt"].detach().clone(),
            "h_out": output[1]["history_prompt"].detach().clone(),
            "s_out": output[0].detach().clone(),
        })

    handle = branch.register_forward_hook(hook)
    start = time.time()
    try:
        for index in range(injection + HORIZON):
            image = get_frame(str(rgb[index]), str(tir[index]))
            if index == 0:
                tracker.initialize(image, {"init_bbox": gt[0].tolist()})
                predictions.append(gt[0].tolist())
                continue
            capture["enabled"] = index >= injection
            capture["calls"] = []
            tracked = tracker.track(image)
            predictions.append(tracked["target_bbox"])
            if capture["enabled"]:
                if len(capture["calls"]) != 2:
                    raise AssertionError("expected RGB and TIR branch calls")
                frames.append({"RGB": capture["calls"][0], "TIR": capture["calls"][1]})
            capture["enabled"] = False
    finally:
        handle.remove()
    if len(frames) != HORIZON:
        raise AssertionError("incomplete replay window")
    pred = np.asarray(predictions, dtype=float)
    n = min(len(pred), len(reference))
    ref_abs_mean = float(np.abs(pred[:n] - reference[:n]).mean())
    ref_abs_max = float(np.abs(pred[:n] - reference[:n]).max())
    ref_frame_max = np.abs(pred[:n] - reference[:n]).max(axis=1)
    first_ref_divergence = next((int(i) for i, v in enumerate(ref_frame_max) if v > 1e-3), None)
    with torch.no_grad():
        rgb_result = replay(branch, frames, name, "RGB")
        tir_result = replay(branch, frames, name, "TIR")
    record = {
        "sequence": name, "frames": len(rgb), "injection_index_zero_based": injection,
        "horizon": HORIZON, "noise_tokens": NOISE_TOKENS, "noise_scale_rms": NOISE_SCALE,
        "baseline_ref_abs_mean_px": ref_abs_mean, "baseline_ref_abs_max_px": ref_abs_max,
        "first_ref_divergence_frame_zero_based": first_ref_divergence,
        "first_prediction_xywh": pred[1].tolist(),
        "first_reference_xywh": reference[1].tolist(),
        "RGB": rgb_result, "TIR": tir_result,
        "elapsed_seconds": time.time() - start,
    }
    temp_path = output_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(str(temp_path), str(output_path))
    return "done %s frames=%d ref_mean_px=%.4f ref_max_px=%.4f sec=%.1f" % (
        name, len(rgb), ref_abs_mean, ref_abs_max, record["elapsed_seconds"])


def summarize(out_dir, names):
    records = []
    for name in names:
        path = out_dir / (name + ".json")
        if path.exists():
            records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return None
    summary = {"sequences": len(records), "metrics": {}, "reference_abs_mean_px":
               float(np.mean([r["baseline_ref_abs_mean_px"] for r in records]))}
    rng = np.random.default_rng(SEED)
    for modality in ("RGB", "TIR"):
        summary["metrics"][modality] = {}
        for measure in ("R_cal", "R_H", "R_S"):
            ks = (1,) if measure == "R_cal" else K_VALUES
            for k in ks:
                def value(record, calibration):
                    ratios = record[modality]["ratios"][calibration]
                    return ratios["R_cal"] if measure == "R_cal" else ratios[str(k)][measure]
                on = np.array([value(r, "on") for r in records], dtype=float)
                off = np.array([value(r, "off") for r in records], dtype=float)
                diff = on - off
                draws = rng.integers(0, len(diff), size=(1000, len(diff)))
                boot = diff[draws].mean(axis=1)
                summary["metrics"][modality][measure + str(k)] = {
                    "on_mean": float(on.mean()), "off_mean": float(off.mean()),
                    "on_minus_off": float(diff.mean()),
                    "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=245)
    parser.add_argument("--sequence", default="")
    parser.add_argument("--tptu", choices=("on", "off"), default="on")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise EnvironmentError("CUDA_VISIBLE_DEVICES must be 1")
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    names = sorted(p.stem for p in REFERENCE.glob("*.txt"))
    if len(names) != 245:
        raise AssertionError("expected 245 LasHeR test sequences")
    if args.sequence:
        if args.sequence not in names:
            raise ValueError(args.sequence)
        names = [args.sequence]
    else:
        names = names[:args.limit]
    out_dir = HERE / ("results_ep30_tptu_" + args.tptu)
    out_dir.mkdir(parents=True, exist_ok=True)
    params = parameters("rgbt", 30)
    if params.search_size != 256 or params.template_size != 128:
        raise AssertionError("wrong crop sizes")
    params.checkpoint = str(CHECKPOINT)
    params.enable_tptu = args.tptu == "on"
    tracker = BATTrack(params)
    for i, name in enumerate(names, start=1):
        with torch.no_grad():
            print("[%d/%d] %s" % (i, len(names), run_one(tracker, name, out_dir, args.force)), flush=True)
        if i % 10 == 0:
            summarize(out_dir, names)
    summary = summarize(out_dir, names)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
