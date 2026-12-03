"""Keep epoch 28 running and start epochs 29 and 30 immediately on GPU 0."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from evaluate_predicted_box_tptu_iou03 import ROOT, evaluate_epoch


def run_epoch(epoch, existing_pid):
    here = Path(__file__).resolve().parent
    if epoch == 28:
        print("Preserving existing epoch 28 runner pid=%d" % existing_pid, flush=True)
        stat_path = Path('/proc') / str(existing_pid) / 'stat'
        while stat_path.exists():
            try:
                state = stat_path.read_text().split(') ', 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == 'Z':
                break
            time.sleep(15)
    else:
        command = [sys.executable, '-u', str(here / 'template_predicted_box_tptu_iou03.py'),
                   '--epochs', str(epoch), '--threads', '2', '--modes', 'baseline', 'corrupt']
        with (here / ('run_ep%d_predicted_box_tptu_iou03.log' % epoch)).open('x') as log:
            child = subprocess.Popen(command, cwd=str(here.parents[1]), stdout=log,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            print('STARTED epoch=%d runner_pid=%d' % (epoch, child.pid), flush=True)
            code = child.wait()
        if code:
            raise RuntimeError('epoch %d runner exited with code %d' % (epoch, code))
    return evaluate_epoch(epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--existing-epoch28-pid', type=int, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    manifest_path = ROOT / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest.update(pid=os.getpid(), epoch_scheduling='parallel',
                    workers_per_epoch=2, total_workers=6,
                    preserved_epoch28_runner_pid=args.existing_epoch28_pid,
                    parallel_started_at=datetime.now().astimezone().isoformat(),
                    status='running')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    reports = []
    errors = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(run_epoch, epoch, args.existing_epoch28_pid): epoch
                   for epoch in (28, 29, 30)}
        for future in as_completed(futures):
            epoch = futures[future]
            try:
                reports.append(future.result())
                reports.sort(key=lambda report: report['epoch'])
                temporary = ROOT / 'summary_all.json.tmp'
                temporary.write_text(json.dumps(reports, indent=2), encoding='utf-8')
                temporary.replace(ROOT / 'summary_all.json')
                print('EVALUATED epoch=%d' % epoch, flush=True)
            except Exception as error:
                errors.append({'epoch': epoch, 'error': repr(error)})
                print('FAILED epoch=%d error=%r' % (epoch, error), flush=True)
    manifest['status'] = 'failed' if errors else 'completed'
    manifest['errors'] = errors
    manifest['updated_at'] = datetime.now().astimezone().isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if errors:
        raise RuntimeError(errors)


if __name__ == '__main__':
    main()
