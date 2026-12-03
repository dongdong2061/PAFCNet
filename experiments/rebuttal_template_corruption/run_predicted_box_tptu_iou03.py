"""Run epochs 28-30 on GPU 0 with two workers, evaluating each epoch."""

import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from evaluate_predicted_box_tptu_iou03 import ROOT, evaluate_epoch


def main():
    here = Path(__file__).resolve().parent
    project = here.parents[1]
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert not ROOT.exists(), "Use a fresh result directory; do not overwrite runs."
    ROOT.mkdir()
    manifest = {
        "started_at": datetime.now().astimezone().isoformat(),
        "pid": os.getpid(),
        "epochs": [28, 29, 30],
        "gpu": 0,
        "workers_per_epoch": 2,
        "epoch_scheduling": "sequential",
        "modes": ["baseline", "corrupt"],
        "enable_tptu": True,
        "tptu_verify_iou_threshold": 0.3,
        "trigger": "first best_score < 0.4, once per sequence",
        "template_source": "current-frame predicted bounding box, RGB/TIR",
        "search_size": 256,
        "template_size": 128,
        "normal_update_interval": 5,
        "normal_update_score_threshold": 0.6,
        "status": "running",
    }
    manifest_path = ROOT / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    reports = []
    try:
        for epoch in manifest["epochs"]:
            command = [sys.executable, "-u", str(here / "template_predicted_box_tptu_iou03.py"),
                       "--epochs", str(epoch), "--threads", "2",
                       "--modes", "baseline", "corrupt"]
            print("Starting epoch %d: %s" % (epoch, command), flush=True)
            with (here / ("run_ep%d_predicted_box_tptu_iou03.log" % epoch)).open("x") as log:
                subprocess.run(command, cwd=str(project), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            reports.append(evaluate_epoch(epoch))
            (ROOT / "summary_all.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    finally:
        manifest["updated_at"] = datetime.now().astimezone().isoformat()
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
