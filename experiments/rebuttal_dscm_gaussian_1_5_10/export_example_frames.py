import json
import shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
DATA=PROJECT/"data/LasHeR"
OUT=HERE/"example_frames"
OUT.mkdir(exist_ok=True)
selection=json.loads((HERE/"selected_examples.json").read_text(encoding="utf-8"))
entries=[]
for i,item in enumerate(selection["selected"],1):
    record=dict(item)
    record["display_index"]=i
    record["frame_one_based"]=item["absolute_frame_zero"]+1
    for modality,folder in (("rgb","visible"),("tir","infrared")):
        frames=sorted(p for p in (DATA/item["sequence"]/folder).iterdir()
                      if p.suffix.lower() in (".jpg",".png",".bmp"))
        source=frames[item["absolute_frame_zero"]]
        target=OUT/("example_%02d_%s%s"%(i,modality,source.suffix.lower()))
        shutil.copyfile(source,target)
        record[modality+"_file"]=target.name
        record[modality+"_source_name"]=source.name
    (OUT/("example_%02d.json"%i)).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    entries.append(record)
(OUT/"manifest.json").write_text(json.dumps(entries,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps([{"sequence":x["sequence"],"frame":x["frame_one_based"]} for x in entries]))
