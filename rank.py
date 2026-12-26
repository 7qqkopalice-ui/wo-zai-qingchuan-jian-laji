"""复核裁切区域，按同一原图去重。输出是排序分值，并非校准后的概率。"""

from metrics import iou, small
from views import reduce_views
from fusion import fuse


def candidates(inputs, *, edge=0.3, tile=0.75, power=0.25, overlap=0.5, wbf=False):
    streams = [reduce_views(hits, edge) for hits in inputs]
    return fuse(
        streams,
        iou=overlap,
        vote_power=power,
        tile_weight=tile,
        covered_weight=0.25,
        wbf=wbf,
    )


def rank(boxes, *, alpha=0.4, relabel=0.6, overlap=0.52):
    """alpha 为检测器权重，relabel 是跨类别修正的额外折扣。"""
    scored = []
    for p in boxes:
        cls, det = p["cls"], p["score"]
        prob = p["prob"]

        def blend(i):
            return det**alpha * (0.001 + 0.999 * prob[i]) ** (1.0 - alpha)

        best = max(range(3), key=prob.__getitem__)
        score = blend(cls)
        if best != cls and blend(best) * relabel > score:
            cls, score = best, blend(best) * relabel
        scored.append(dict(p, cls=cls, score=score, detector_score=det))
    kept = []
    for p in sorted(scored, key=lambda p: -p["score"]):
        if not any(
            iou(p["box"], q["box"]) > (overlap if p["cls"] == q["cls"] else 0.72)
            for q in kept
        ):
            kept.append(p)
    return kept


def select(boxes, thresholds, limit=100):
    return [p for p in boxes if p["score"] >= thresholds[p["cls"]]][:limit]


def contained(inner, outer):
    """同类小框至少八成落在更高分框内，按重复局部处理。瓶子和瓶盖可共存。"""
    if inner["cls"] != outer["cls"]:
        return False
    x, y, r, b = inner["box"]
    l, t, u, v = outer["box"]
    intersection = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
    return intersection >= 0.8 * (r - x) * (b - y)


def split_by_size(boxes, w, h, policy, limit=100):
    kept = []
    for p in boxes:
        t = policy["small" if small(p["box"], w, h) else "regular"]
        if p["score"] >= t and not any(contained(p, q) for q in kept):
            kept.append(p)
    return kept[:limit]
