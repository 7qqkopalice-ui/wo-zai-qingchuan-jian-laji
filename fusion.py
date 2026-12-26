"""按图融合已做过同类 NMS 的预测。只用 CPU，不设展示阈值。"""
from collections import defaultdict
from math import isfinite

import numpy as np


def _intersections(items):
    x, y, right, bottom = np.asarray([p["box"] for p in items], dtype=float).T
    w = np.maximum(0, np.minimum.outer(right, right) - np.maximum.outer(x, x))
    h = np.maximum(0, np.minimum.outer(bottom, bottom) - np.maximum.outer(y, y))
    return w * h, (right - x) * (bottom - y)


def _groups(items, models, iou):
    """以最高分框为锚点，按分数从其余每个模型取至多一票。"""
    inter, area = _intersections(items)
    near = inter >= iou * (np.add.outer(area, area) - inter)
    used = set()
    for i, anchor in enumerate(items):
        if i in used:
            continue
        seen = {models[i]}
        group = [anchor]
        for j in np.flatnonzero(near[i, i + 1:]) + i + 1:
            if j not in used and models[j] not in seen:
                group.append(items[j])
                seen.add(models[j])
                used.add(j)
        yield group


def fuse(lists, *, iou=0.5, vote_power=1.0, tile_weight=0.5,
         covered_weight=0.25, wbf=False):
    """同类投票，返回降序新列表。单模型只清洗和排序。

    多模型基础分 = 各模型分数的均值（缺票记 0）× 投票率 ** vote_power。
    只有切片支持时再乘 tile_weight。若最高分来源为切片，且框面积的
    80% 以上被更高分同类框覆盖，再乘 covered_weight，减轻局部重复框。
    wbf 控制坐标是否按原始分数加权，view 始终取最高分来源。
    """
    n = len(lists)
    if n > 6 or not 0 < iou <= 1 or not isfinite(vote_power) or vote_power < 0:
        raise ValueError("expected up to 6 branches, 0 < iou <= 1 and finite vote_power >= 0")
    if not (0 <= tile_weight <= 1 and 0 <= covered_weight <= 1):
        raise ValueError("weights must be in [0, 1]")

    by_class = defaultdict(list)
    for model, boxes in enumerate(lists):
        for p in boxes:
            try:
                score = float(p["score"])
                x, y, right, bottom = box = list(map(float, p["box"]))
            except (TypeError, ValueError, KeyError, OverflowError):
                continue
            if not (0 <= score <= 1 and all(map(isfinite, box)) and x < right and y < bottom):
                continue
            q = dict(p, box=box, score=score, votes=1, full_votes=int(p["view"] == "full"))
            by_class[p["cls"]].append((q, model))

    out = []
    for pairs in by_class.values():
        pairs.sort(key=lambda pair: -pair[0]["score"])
        items, models = zip(*pairs)
        if n == 1:
            out.extend(items)
            continue

        merged = []
        for group in _groups(items, models, iou):
            total = sum(p["score"] for p in group)
            full = sum(p["full_votes"] for p in group)
            score = total / n * (len(group) / n) ** vote_power
            if not full:
                score *= tile_weight
            q = dict(group[0], score=score, votes=len(group), full_votes=full)
            if wbf and len(group) > 1 and total:
                q["box"] = [sum(p["box"][i] * p["score"] for p in group) / total
                            for i in range(4)]
            merged.append(q)

        if covered_weight < 1 and len(merged) > 1:
            inter, area = _intersections(merged)
            scores = np.asarray([p["score"] for p in merged])
            covered = (inter > 0.8 * area[:, None]) & (scores[None, :] > scores[:, None])
            for i in np.flatnonzero(covered.any(axis=1)):
                if merged[i]["view"] != "full":
                    merged[i]["score"] *= covered_weight
        out.extend(merged)
    return sorted(out, key=lambda p: -p["score"])
