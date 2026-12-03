"""Natural full-sequence tracking with only ChannelCalibrator enabled/bypassed."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from lib.test.parameter.bat import parameters
from lib.test.tracker.bat import BATTrack
from lib.train.dataset.LasHeR_trainingSet import get_frame
from rgbt.utils import IoU

HERE=Path(__file__).resolve().parent
DATA=PROJECT/'data/LasHeR'
P=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))

def files_gt(seq):
    folder=DATA/seq
    files=lambda d: sorted(p for p in (folder/d).iterdir() if p.suffix.lower() in ('.jpg','.png','.bmp'))
    rgb,tir=files('visible'),files('infrared')
    gt=np.loadtxt(str(folder/'visible.txt'),delimiter=',',ndmin=2)
    assert len(rgb)==len(tir)==len(gt) and gt.shape[1]==4,(seq,len(rgb),len(tir),gt.shape)
    return rgb,tir,gt

def observe(index,bbox,gt,score,cal_calls,cal_enabled):
    valid=bool(np.isfinite(gt).all() and (gt[2:]>0).all())
    assert np.isfinite(bbox).all(),(index,bbox)
    return dict(frame_id=index+1,frame_index_zero_based=index,
                bbox_xywh=[float(v) for v in bbox],gt_xywh=[float(v) for v in gt],
                gt_valid=valid,iou=float(IoU(np.asarray(bbox,dtype=float),gt)) if valid else None,
                confidence=None if score is None else float(score),is_initialization=index==0,
                calibrator_calls=cal_calls,enabled_calibration_calls=cal_calls if cal_enabled else 0)

def run(seq,mode):
    folder=HERE/'results_ep30'/mode
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/(seq+'.json')
    if target.exists():print('skip',mode,seq,flush=True);return
    seed=int.from_bytes(hashlib.sha256(('20261027:'+seq).encode()).digest()[:8],'little')%(2**31)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    rgb,tir,gt=files_gt(seq)
    assert np.isfinite(gt[0]).all() and (gt[0,2:]>0).all()
    params=parameters('rgbt',30)
    checkpoint=PROJECT/'output/checkpoints/train/bat/rgbt/BATrack_ep0030.pth.tar'
    checkpoint_stat=checkpoint.stat()
    params.checkpoint=str(checkpoint);params.enable_tptu=False
    assert params.search_size==256 and params.template_size==128
    tracker=BATTrack(params)
    calibrator=tracker.network.backbone.adap_st_branch.calibrator
    original=calibrator.forward
    enabled=mode=='calibration_on'
    calls=[0]
    def forward(x,gamma,beta):
        calls[0]+=1
        return original(x,gamma,beta) if enabled else x
    calibrator.forward=forward
    started=time.time()
    rows=[]
    try:
        tracker.initialize(get_frame(str(rgb[0]),str(tir[0])),{'init_bbox':gt[0].tolist()})
        assert tracker.interval==5 and tracker.threshold_score==.6 and not tracker.enable_tptu
        rows.append(observe(0,gt[0],gt[0],None,0,enabled))
        for index in range(1,len(rgb)):
            previous=calls[0]
            out=tracker.track(get_frame(str(rgb[index]),str(tir[index])))
            n=calls[0]-previous
            assert n==2,(seq,mode,index,n)
            rows.append(observe(index,out['target_bbox'],gt[index],out['best_score'],n,enabled))
            if index%200==0:
                recent=[r['iou'] for r in rows[max(1,len(rows)-200):] if r['iou'] is not None]
                print('%s %s frame=%d/%d recent_mean=%.6f elapsed=%.1f'%
                      (mode,seq,index+1,len(rgb),float(np.mean(recent)),time.time()-started),flush=True)
    finally:
        calibrator.forward=original
    assert checkpoint.stat().st_mtime_ns==checkpoint_stat.st_mtime_ns
    record=dict(sequence=seq,mode=mode,calibration=enabled,frames=len(rgb),epoch=30,
        search_size=256,template_size=128,seed=seed,noise_injected=False,
        calibration_scope='ChannelCalibrator only; attention propagation retained; setting applied from first model prediction',
        ground_truth_source=str(DATA/seq/'visible.txt'),
        iou_convention='rgbt.utils.IoU with unrounded predictions and original visible GT; positive width/height required; zero coordinates allowed',
        checkpoint=str(checkpoint),checkpoint_size=checkpoint_stat.st_size,
        checkpoint_mtime_ns=checkpoint_stat.st_mtime_ns,
        update_interval=5,update_score_threshold=.6,tptu=False,
        rows=rows,elapsed_seconds=time.time()-started)
    temporary=target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(record,indent=2),encoding='utf-8')
    temporary.replace(target)
    valid=[r['iou'] for r in rows[1:] if r['iou'] is not None]
    print('DONE %s %s frames=%d mean_iou=%.6f seconds=%.1f'%
          (mode,seq,len(rgb),float(np.mean(valid)),record['elapsed_seconds']),flush=True)
    del tracker
    torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['calibration_on','calibration_off'],required=True)
    args=parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='1'
    torch.set_num_threads(1);torch.cuda.set_device(0)
    names=sorted(P['sequences'],key=lambda s:len(files_gt(s)[0]))
    print('Execution order:',names,flush=True)
    with torch.no_grad():
        for seq in names:run(seq,args.mode)
    print('ALL COMPLETE',args.mode,flush=True)

if __name__=='__main__':main()
