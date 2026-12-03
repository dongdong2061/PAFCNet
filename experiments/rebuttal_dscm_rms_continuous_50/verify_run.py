import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol.json').read_text())
partial='--partial' in sys.argv
names=[s for s in P['sequences'] if (HERE/'results_ep30'/(s+'_channel_rms.pt')).exists()] if partial else P['sequences']
torch.set_num_threads(1)
directions_checked=0
perturbations_checked=0
norm_relative_error_max=0.
ratios={str(a):[] for _,a in P['levels']}
for seq in names:
    r=json.loads((HERE/'results_ep30'/(seq+'.json')).read_text())
    Z=torch.load(str(HERE/'results_ep30'/(seq+'_unit_noise.pt')),map_location='cpu')
    scales=torch.load(str(HERE/'results_ep30'/(seq+'_channel_rms.pt')),map_location='cpu')
    for modality,field in [('RGB','state'),('TIR','statei')]:
        assert tuple(Z[field].shape)==(50,1,64,768)
        for i,z in enumerate(Z[field]):
            m=r['noise'][modality]['per_frame'][i]
            assert hashlib.sha256(z.numpy().tobytes()).hexdigest()==m['unit_noise_sha256']
            assert abs(float(z.mean()))<.025 and abs(float(z.std(unbiased=False))-1)<.025
            directions_checked+=1
    for key,arm in r['arms'].items():
        assert arm['calibrator_calls_per_frame']==[2]*50
        assert arm['calibration_enabled_calls_per_frame']==([2]*50 if arm['calibration'] else [0]*50)
        assert len(arm['injections'])==(50 if arm['sigma'] else 0)
        assert len(arm['curve'])==51
        for e in arm['injections']:
            i=e['relative_frame']-1
            for modality,field in [('RGB','state'),('TIR','statei')]:
                s=scales[key][field][i]
                assert tuple(s.shape)==(1,1,768) and torch.isfinite(s).all() and (s>=0).all()
                m=e['modalities'][modality]
                assert hashlib.sha256(s.numpy().tobytes()).hexdigest()==m['channel_rms_sha256']
                noise=arm['sigma']*s*Z[field][i]
                assert hashlib.sha256(noise.numpy().tobytes()).hexdigest()==m['added_noise_sha256']
                assert m['unit_noise_sha256']==r['noise'][modality]['per_frame'][i]['unit_noise_sha256']
                norm=float(torch.linalg.vector_norm(noise.double()))
                relative_error=abs(norm-m['added_noise_norm'])/norm if norm else 0.
                norm_relative_error_max=max(norm_relative_error_max,relative_error)
                assert abs(norm-m['added_noise_norm'])<=max(1e-4,1e-5*norm), (seq,key,i,modality,relative_error)
                hnorm=float((s.double().pow(2).sum()*64).sqrt())
                assert abs(hnorm-m['history_norm_before'])<=max(1e-4,2e-6*hnorm)
                ratios[str(arm['sigma'])].append(m['noise_to_history_norm_ratio'])
                perturbations_checked+=1
    assert r['restore_bbox_error_max']<1e-5 and r['previous_clean_iou_error_max']<1e-6
result=dict(sequences_completed=len(names),independent_standard_normal_tensors=directions_checked,
            rms_scaled_perturbations_reconstructed=perturbations_checked,injections_per_noisy_arm=50,
            calibrator_calls_per_frame=2,all_checks_passed=True,
            float64_vs_recorded_float32_norm_relative_error_max=norm_relative_error_max,
            observed_noise_to_history_norm_ratio={k:dict(mean=float(np.mean(v)),minimum=min(v),maximum=max(v)) for k,v in ratios.items()})
(HERE/('partial_verification.json' if partial else 'run_verification.json')).write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
