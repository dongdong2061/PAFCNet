import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
jobs=HERE/'jobs.json'
if jobs.exists():
    for job in json.loads(jobs.read_text()):
        try:os.kill(job['pid'],0)
        except ProcessLookupError:continue
        raise RuntimeError('Previous job may still be active: %s'%job)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
records=[]
for mode in ['calibration_on','calibration_off']:
    with (HERE/(mode+'.log')).open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(HERE/'run_full_sequence.py'),'--mode',mode],
            cwd=str(HERE.parents[1]),env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    records.append(dict(pid=p.pid,mode=mode,start_unix=time.time(),physical_gpu=1))
jobs.write_text(json.dumps(records,indent=2))
print(json.dumps(records))
