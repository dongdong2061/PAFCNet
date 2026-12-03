import json
import os
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
pid_file=here/'job.json'
if pid_file.exists():
    job=json.loads(pid_file.read_text())
    try: os.kill(job['pid'],0)
    except ProcessLookupError: pass
    else: raise RuntimeError('Existing job may still be running: %s'%job)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
with (here/'run_gpu1.log').open('a') as log:
    process=subprocess.Popen([sys.executable,'-u',str(here/'run_continuous_gaussian.py')],
                             cwd=str(here.parents[1]),env=env,stdin=subprocess.DEVNULL,
                             stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
job={'pid':process.pid,'start_unix':time.time(),'physical_gpu':1,'script':'run_continuous_gaussian.py'}
pid_file.write_text(json.dumps(job,indent=2))
print(json.dumps(job))
