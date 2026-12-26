"""整图和重叠切片共用一套前向，所有坐标都回到原图。"""
import math
import numpy as np
from detect import Detector, PARAMS, merge, restore, tiles


def regions(w, h, grid=2):
    if not grid:
        return []
    if grid == 2:
        return tiles(w, h)
    if grid != 3:
        raise ValueError(grid)
    cw, ch = math.ceil(w * 5 / 13), math.ceil(h * 5 / 13)
    return [(x, y, x+cw, y+ch) for y in (0, (h-ch)//2, h-ch)
            for x in (0, (w-cw)//2, w-cw)]


def infer(detector, bgr, imgsz, grid=2, batch=5, flip=False, floor=.003):
    h, w = bgr.shape[:2]
    tileset = [(0, 0, w, h)] + regions(w, h, grid)
    hits = []
    for first in range(0, len(tileset), batch):
        chunk = tileset[first:first+batch]
        ims = [bgr[t:b, l:r] for l, t, r, b in chunk]
        if flip:
            ims = [np.ascontiguousarray(im[:, ::-1]) for im in ims]
        options = dict(PARAMS, imgsz=imgsz, conf=floor, batch=len(chunk))
        results = detector.net.predict(ims, device=detector.device, **options)
        for k, (roi, result) in enumerate(zip(chunk, results, strict=True), first):
            a, b, c, d = roi
            margin = max(1., .004 * max(c-a, d-b))
            for x, y, r, z, score, cls in result.boxes.data.cpu().tolist():
                if flip:
                    x, r = c-a-r, c-a-x
                box = restore((x, y, r, z), roi)
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                edge = (a>0 and x<margin or b>0 and y<margin or
                        c<w and r>c-a-margin or d<h and z>d-b-margin)
                hits.append(dict(box=box, cls=int(cls), score=score,
                                 view=f"tile{k}" if k else "full", edge=edge))
    return hits


def reduce_views(hits, edge_weight=.25, grid=True):
    return merge([dict(p, score=p["score"] * edge_weight) if p.get("edge") else p
                  for p in hits if grid or p["view"]=="full"])
