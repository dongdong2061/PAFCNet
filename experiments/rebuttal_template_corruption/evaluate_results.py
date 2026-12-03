"""Evaluate complete paired LasHeR results with the project's installed rgbt API."""

import json
from pathlib import Path

from rgbt import LasHeR


ROOT = Path(__file__).resolve().parent / "results_paper_update"
EXPECTED = 245


def metrics(dataset, name, seqs=None):
    return {"PR": float(dataset.PR(tracker_name=name, seqs=seqs)[0]),
            "NPR": float(dataset.NPR(tracker_name=name, seqs=seqs)[0]),
            "SR": float(dataset.SR(tracker_name=name, seqs=seqs)[0])}


def evaluate_epoch(epoch):
    folder = ROOT / ("ep%02d" % epoch)
    for mode in ("baseline", "corrupt"):
        count = len(list((folder / mode).glob("*.txt")))
        if count != EXPECTED:
            raise RuntimeError("ep%d %s: %d/%d sequences" %
                               (epoch, mode, count, EXPECTED))

    dataset = LasHeR()
    for mode in ("baseline", "corrupt"):
        dataset(tracker_name=mode, result_path=str(folder / mode),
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
