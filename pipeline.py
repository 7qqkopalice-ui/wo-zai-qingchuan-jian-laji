"""D+ 多尺度候选融合与两级复核。"""

import numpy as np
from detect import Detector
from protocol import branch, weight
from views import infer, regions
from rank import candidates, rank, split_by_size


def screen(proposals, image, verifier):
    probs = verifier.predict(image, [p["box"] for p in proposals])
    return [dict(p, prob=v.tolist()) for p, v in zip(proposals, probs, strict=True)]


def context_check(proposals, image, verifier):
    # 仅在首轮复核给出前景证据时才执行较大的网络，过滤纯背景。
    pool = [p for p in proposals if max(p["prob"][:3]) >= 0.05]
    probs = verifier.predict(image, [p["box"] for p in pool])
    return [dict(p, context=v.tolist()) for p, v in zip(pool, probs, strict=True)]


def blend(rows, mix):
    if not mix:
        return rows
    return [
        dict(
            p,
            prob=[
                max(a, 1e-9) ** (1.0 - mix) * max(b, 1e-9) ** mix
                for a, b in zip(p["prob"], p["context"], strict=True)
            ],
        )
        for p in rows
        if "context" in p
    ]


def rerank(rows, spec):
    return rank(blend(rows, spec["context"]), **spec["scoring"])


def layers(boxes, size, policy, extra):
    main = split_by_size(boxes, *size, policy)
    ids = set(map(id, main))
    weak = [p for p in split_by_size(boxes, *size, extra) if id(p) not in ids][:8]
    return main, weak


class Pipeline:
    def __init__(self, device, spec):
        self.device = device
        self.spec = spec
        self.models = {}
        self.verifier = None
        self.context = None

    def model(self, label):
        if label not in self.models:
            self.models[label] = Detector(weight(label), self.device)
        return self.models[label]

    def proposals(self, image):
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        all_hits = []
        for name in self.spec["branches"]:
            label, kw = branch(name)
            all_hits.append(infer(self.model(label), bgr, **kw))
        return candidates(all_hits, **self.spec["fusion"])[:100]

    def review(self, proposals, image):
        from verifier import Verifier

        device = "cpu" if self.device == "cpu" else "cuda:0"
        if self.verifier is None:
            self.verifier = Verifier(device)
        rows = screen(proposals, image, self.verifier)
        if self.spec["context"]:
            from context import Verifier as Context

            if self.context is None:
                self.context = Context(device)
            rows = context_check(rows, image, self.context)
        return rows

    def predict(self, image):
        rows = self.review(self.proposals(image), image)
        return rerank(rows, self.spec)

    def tiles(self, size):
        grids = {branch(k)[1]["grid"] for k in self.spec["branches"]}
        return [roi for grid in sorted(grids) for roi in regions(*size, grid)]
