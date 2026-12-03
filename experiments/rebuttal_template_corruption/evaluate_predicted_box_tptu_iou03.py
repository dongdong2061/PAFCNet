"""Evaluate paired fresh runs with TPTU enabled and IoU threshold 0.3."""

import json
from pathlib import Path

from rgbt import LasHeR


ROOT = Path(__file__).resolve().parent / "results_predicted_box_tptu_iou03"
BASELINE_ROOT = ROOT
EXPECTED = 245


def metrics(dataset, name, seqs=None):
    return {"PR": float(dataset.PR(tracker_name=name, seqs=seqs)[0]),
            "NPR": float(dataset.NPR(tracker_name=name, seqs=seqs)[0]),
            "SR": float(dataset.SR(tracker_name=name, seqs=seqs)[0])}


def evaluate_epoch(epoch):
    folder = ROOT / ("ep%02d" % epoch)
    paths = {"baseline": BASELINE_ROOT / ("ep%02d" % epoch) / "baseline",
             "corrupt": folder / "corrupt"}
    for mode, path in paths.items():
        count = len(list(path.glob("*.txt")))
        if count != EXPECTED:
            raise RuntimeError("ep%d %s: %d/%d sequences" %
                               (epoch, mode, count, EXPECTED))
        event_paths = sorted(path.glob("*.json"))
        assert len(event_paths) == EXPECTED
        assert {p.stem for p in event_paths} == {p.stem for p in path.glob("*.txt")}
        for event_path in event_paths:
            event = json.loads(event_path.read_text(encoding="utf-8"))
            assert event["enable_tptu"] is True
            assert event["tptu_verify_iou_threshold"] == 0.3

    dataset = LasHeR()
    for mode in ("baseline", "corrupt"):
        dataset(tracker_name=mode, result_path=str(paths[mode]),
                bbox_type="ltwh")
    triggered = []
    events = []
    for path in sorted((folder / "corrupt").glob("*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        events.append(event)
        if event["injection"] is not None:
            triggered.append(event["sequence"])
    if len(events) != EXPECTED:
        raise RuntimeError("ep%d: %d/%d injection records" %
                           (epoch, len(events), EXPECTED))

    report = {"epoch": epoch, "sequences": EXPECTED,
              "intervention": "one forced update from current-frame predicted box at first score < 0.4",
              "baseline_path": str(paths["baseline"]),
              "baseline_recomputed": True,
              "enable_tptu": True,
              "tptu_verify_iou_threshold": 0.3,
              "triggered_sequences": len(triggered),
              "all": {mode: metrics(dataset, mode)
                      for mode in ("baseline", "corrupt")}}
    if triggered:
        report["triggered_only"] = {
            mode: metrics(dataset, mode, triggered)
            for mode in ("baseline", "corrupt")}
    for group in ("all", "triggered_only"):
        if group in report:
            report[group]["delta_corrupt_minus_baseline"] = {
                key: report[group]["corrupt"][key] - report[group]["baseline"][key]
                for key in ("PR", "NPR", "SR")}
    (folder / "summary.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    reports = [evaluate_epoch(epoch) for epoch in (28, 29, 30)]
    (ROOT / "summary_all.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8")
