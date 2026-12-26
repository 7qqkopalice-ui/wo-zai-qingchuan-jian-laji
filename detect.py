"""单图推理。Ultralytics Results.boxes 已还原到输入视图，不能再次反补边。"""
import time
import math
import os
from pathlib import Path
import numpy as np

PARAMS=dict(imgsz=640,conf=.001,iou=.70,max_det=300,rect=False,half=False,
            agnostic_nms=False,augment=False,batch=1,verbose=False,save=False)
MERGE=.55

def tiles(w,h):
    if min(w,h)<1:raise ValueError("图片尺寸必须为正")
    a,b=math.ceil(5*w/9),math.ceil(5*h/9)
    return [(x,y,x+a,y+b) for y in (0,h-b) for x in (0,w-a)]

def restore(box,region):
    x,y,r,b=region
    return [min(r,max(x,x+box[0])),min(b,max(y,y+box[1])),
            min(r,max(x,x+box[2])),min(b,max(y,y+box[3]))]

def merge(candidates,overlap=MERGE,limit=300):
    """按分数贪心去重。使用连续面积，只有同类之间才可抑制。"""
    if not candidates:return []
    ordered=sorted(candidates,key=lambda p:-p["score"])
    boxes=np.asarray([p["box"] for p in ordered],dtype=float)
    cls=np.asarray([p["cls"] for p in ordered])
    areas=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    ids=np.flatnonzero(areas>0)
    kept=[]
    while ids.size and len(kept)<limit:
        i=ids[0]
        kept.append(ordered[i])
        ids=ids[1:]
        if not ids.size:break
        wh=np.minimum(boxes[i,2:],boxes[ids,2:])-np.maximum(boxes[i,:2],boxes[ids,:2])
        inter=np.maximum(wh,0).prod(axis=1)
        ids=ids[(cls[ids]!=cls[i]) | (inter/(areas[i]+areas[ids]-inter)<=overlap)]
    return kept

class Detector:
    def __init__(self,weights,device="cpu"):
        if not Path(weights).is_file():raise FileNotFoundError(weights)
        os.environ.setdefault("YOLO_OFFLINE","true")
        os.environ.setdefault("YOLO_CONFIG_DIR",str(Path(".cache/yolo").resolve()))
        Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True,exist_ok=True)
        import torch
        from ultralytics import YOLO
        self.device=torch.device("cuda:"+str(device) if str(device).isdigit() else device)
        if self.device.type=="cuda" and (self.device.index or 0)>=torch.cuda.device_count():
            raise ValueError("请选择已分配的可见 GPU")
        self.net=YOLO(str(weights),task="detect")
        if len(self.net.names)!=3:raise ValueError("请加载本项目的三类训练权重")
        self.sync=(lambda:torch.cuda.synchronize(self.device)) if self.device.type=="cuda" else (lambda:None)

    def predict(self,image,tiled=False):
        self.sync()
        start=time.perf_counter()
        w,h=image.size
        regions=[(0,0,w,h)]+(tiles(w,h) if tiled else [])
        hits=[]
        for k,region in enumerate(regions):
            view=image.crop(region) if k else image
            result=self.net.predict(view,device=self.device,**PARAMS)[0]
            for x,y,r,b,score,cls in result.boxes.data.cpu().tolist():
                box=restore((x,y,r,b),region)
                if box[2]>box[0] and box[3]>box[1]:
                    hits.append(dict(box=box,cls=int(cls),score=score,view=f"tile{k}" if k else "full"))
        final=merge(hits)
        self.sync()
        return dict(before=hits,after=final,ms=1000*(time.perf_counter()-start))
