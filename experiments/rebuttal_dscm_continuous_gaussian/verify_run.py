import hashlib
import json
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
p=json.loads((HERE/'protocol.json').read_text())
directions_checked=0
for name in p['sequences']:
    r=json.loads((HERE/'results_ep30'/(name+'.json')).read_text())
    tensor=torch.load(str(HERE/'results_ep30'/(name+'_unit_noise.pt')),map_location='cpu')
    for modality,field in [('RGB','state'),('TIR','statei')]:
        assert tuple(tensor[field].shape)==(10,1,64,768)
        for k,noise in enumerate(tensor[field]):
            meta=r['noise'][modality]['per_frame'][k]
            assert hashlib.sha256(noise.numpy().tobytes()).hexdigest()==meta['unit_noise_sha256']
            assert abs(float(noise.mean()))<.025
            assert abs(float(noise.std(unbiased=False))-1)<.025
            directions_checked+=1
    for arm in r['arms'].values():
        assert arm['calibrator_calls_per_frame']==[2]*10
        assert arm['calibration_enabled_calls_per_frame']==([2]*10 if arm['calibration'] else [0]*10)
        assert len(arm['injections'])==(10 if arm['sigma'] else 0)
        for event in arm['injections']:
            k=event['relative_frame']
            for modality in ['RGB','TIR']:
                meta=r['noise'][modality]['per_frame'][k-1]
                actual=event['modalities'][modality]
                assert actual['unit_noise_sha256']==meta['unit_noise_sha256']
                assert abs(actual['added_noise_norm']-arm['sigma']*meta['unit_noise_norm'])<.002
    assert r['restore_bbox_error_max']<1e-5
    assert r['previous_clean_iou_error_max']<1e-6
    assert r['previous_first_frame_iou_error_max']<1e-6
result={'sequences_completed':len(p['sequences']),'independent_unit_noise_tensors_checked':directions_checked,
        'injections_per_noisy_arm':10,'calibrator_calls_per_frame':2,'all_checks_passed':True}
(HERE/'run_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
