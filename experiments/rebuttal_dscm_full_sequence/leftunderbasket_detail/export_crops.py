"""Reconstruct actual search inputs from recorded previous-frame states; no inference."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
sys.path.insert(0,str(PROJECT))
from lib.train.data.processing_utils import sample_target
from lib.train.dataset.LasHeR_trainingSet import get_frame

SEQ='leftunderbasket'
START,END=635,700
KEYFRAMES=[640,650,660,670,690,697]
BASE=HERE.parent
records={key:json.loads((BASE/'results_ep30'/folder/(SEQ+'.json')).read_text())
         for key,folder in [('on','calibration_on'),('off','calibration_off')]}
DATA=PROJECT/'data/LasHeR'/SEQ
listing=lambda folder:sorted(p for p in (DATA/folder).iterdir() if p.suffix.lower() in ('.jpg','.png','.bmp'))
rgb,tir=listing('visible'),listing('infrared')
OUT=HERE/'search_crops'
OUT.mkdir(exist_ok=True)

if '--extra-frame' in sys.argv:
    frame=int(sys.argv[sys.argv.index('--extra-frame')+1])
    image=get_frame(str(rgb[frame-1]),str(tir[frame-1]))
    for modality,channels in [('rgb',slice(0,3)),('tir',slice(3,6))]:
        path=OUT/f'frame_{frame:04d}_full_{modality}.png'
        assert cv2.imwrite(str(path),cv2.cvtColor(image[:,:,channels],cv2.COLOR_RGB2BGR))
    print(json.dumps({'extra_full_frame':frame,'modalities':['rgb','tir']}))
    raise SystemExit(0)

def project(box,x0,y0,scale):
    x,y,w,h=box
    return [(x-x0)*scale,(y-y0)*scale,w*scale,h*scale]
def visibility(box):
    x,y,w,h=box
    area=max(0,min(256,x+w)-max(0,x))*max(0,min(256,y+h)-max(0,y))
    return area/(w*h) if w>0 and h>0 else 0.
def save_image(path,array):
    assert array.shape[2]==3
    assert cv2.imwrite(str(path),cv2.cvtColor(array,cv2.COLOR_RGB2BGR))

entries=[];csv_rows=[]
for frame in range(START,END+1):
    image=get_frame(str(rgb[frame-1]),str(tir[frame-1]))
    item=dict(frame_id=frame,rgb_source=rgb[frame-1].name,tir_source=tir[frame-1].name,
              source_image_size=[int(image.shape[1]),int(image.shape[0])],
              gt_xywh=records['on']['rows'][frame-1]['gt_xywh'],crops={})
    for key,record in records.items():
        now=record['rows'][frame-1]
        assert now['frame_id']==frame
        item[key]=dict(bbox_xywh=now['bbox_xywh'],iou=now['iou'])
    for key,record in records.items():
        previous=record['rows'][frame-2]['bbox_xywh']
        patch,scale,mask=sample_target(image,previous,4.0,output_sz=256)
        assert patch.shape==(256,256,6)
        x,y,w,h=previous
        size=math.ceil(math.sqrt(w*h)*4.0)
        x0=round(x+.5*w-.5*size);y0=round(y+.5*h-.5*size)
        assert abs(scale-256/size)<1e-12
        fields={name:project(b,x0,y0,scale) for name,b in [
            ('gt',item['gt_xywh']),('on',item['on']['bbox_xywh']),('off',item['off']['bbox_xywh'])]}
        crop=dict(previous_bbox_xywh=previous,source_origin_xy=[x0,y0],source_side=size,
                  resize_factor=scale,output_size=256,boxes_search_xywh=fields,
                  gt_visible_fraction=visibility(fields['gt']),
                  padding_fraction=float(mask.mean()))
        for modality,channels in [('rgb',slice(0,3)),('tir',slice(3,6))]:
            name=f'frame_{frame:04d}_{key}_{modality}.png'
            save_image(OUT/name,patch[:,:,channels])
            crop[modality+'_file']=name
            crop[modality+'_pixel_sha256']=hashlib.sha256(patch[:,:,channels].tobytes()).hexdigest()
        item['crops'][key]=crop
        csv_rows.append(dict(frame_id=frame,search_source=key,source_x0=x0,source_y0=y0,
            source_side=size,resize_factor=scale,gt_visible_fraction=crop['gt_visible_fraction'],
            **{f'{name}_{coord}':box[j] for name,box in fields.items()
               for j,coord in enumerate(['x','y','w','h'])},
            on_iou=item['on']['iou'],off_iou=item['off']['iou']))
    if frame in KEYFRAMES:
        for modality,channels in [('rgb',slice(0,3)),('tir',slice(3,6))]:
            name=f'frame_{frame:04d}_full_{modality}.png'
            save_image(OUT/name,image[:,:,channels]);item['full_'+modality+'_file']=name
    entries.append(item)
manifest=dict(sequence=SEQ,frame_start=START,frame_end=END,keyframes=KEYFRAMES,
    crop_rule='Exact tracker sample_target(current_image, previous returned bbox, search_area_factor=4, output_sz=256)',
    image_loading='Exact tracker get_frame; RGB resized to TIR dimensions when required',
    coordinate_rule='Returned image-space boxes and GT projected with actual integer crop origin and resize factor',
    shared_view='Use the calibration-on search crop for both original image-space predictions; no shared-input inference is performed',
    frames=entries)
(HERE/'crop_manifest.json').write_text(json.dumps(manifest,indent=2))
with (HERE/'bbox_search_coordinates.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
print(json.dumps(dict(frames=len(entries),search_crops=len(entries)*4,keyframes=KEYFRAMES)))
