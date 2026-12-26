"""D+ 可选上下文复核器。冻结 DINOv2 ViT-B/14，输入原图 280×280 裁切。"""
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from verifier import ROOT, Encoder as SmallEncoder, sha


OUT = ROOT
BACKBONE = OUT / "dinov2_vitb14_pretrain.pth"
BACKBONE_SHA = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"
HEAD = OUT / "context.npz"
BATCH = 16
GRID = 20
SIDE = 14 * GRID
DIM = 768


def crop(image, box):
    """扩大上下文。池化权重始终只取候选框与各格网相交的面积。"""
    xyxy = np.asarray(box, dtype=np.float64)
    if xyxy.shape != (4,) or not np.isfinite(xyxy).all():
        raise ValueError("expected a finite xyxy box")
    lo, hi = np.clip(xyxy.reshape(2, 2), 0, image.size)
    wh = hi - lo
    if np.any(wh <= 0):
        raise ValueError("box has no area inside image")
    center = (lo + hi) / 2
    half = np.maximum(wh * 1.8, wh.max() * 1.3) / 2
    a = np.maximum(center - half, 0)
    b = np.minimum(center + half, image.size)
    result = image.resize((SIDE, SIDE), Image.Resampling.BICUBIC, box=(*a, *b))
    first, last = (np.stack((lo, hi)) - a) * GRID / (b - a)
    idx = np.arange(GRID)[:, None]
    wx, wy = np.maximum(0, np.minimum(idx + 1, last) - np.maximum(idx, first)).T
    mask = np.outer(wy, wx).astype(np.float32).ravel()
    return np.asarray(result), mask / mask.sum()


class Encoder(SmallEncoder):
    """沿用小模型的输入归一化、十二层前向、CLS 和框内特征池化。"""
    def __init__(self, device):
        self.device = torch.device(device)
        if sha(BACKBONE) != BACKBONE_SHA:
            raise ValueError("DINOv2 ViT-B/14 checksum mismatch")
        weights = torch.load(BACKBONE, map_location="cpu", weights_only=True)
        self.state = {name: w.to(self.device) for name, w in weights.items()}
        self.mean = torch.tensor([.485, .456, .406], device=self.device)
        self.std = torch.tensor([.229, .224, .225], device=self.device)
        pos = self.state["pos_embed"]
        patch = pos[:, 1:].transpose(1, 2).reshape(1, DIM, 37, 37)
        patch = F.interpolate(patch, scale_factor=(GRID + .1) / 37,
                              mode="bicubic", align_corners=False)
        self.pos = torch.cat((pos[:, :1], patch.flatten(2).transpose(1, 2)), dim=1)

    def _norm(self, x, name):
        return F.layer_norm(x, (DIM,), self.state[name + ".weight"],
                            self.state[name + ".bias"], eps=1e-6)

    def _block(self, x, prefix):
        batch, length, _ = x.shape
        x1 = self._norm(x, prefix + "norm1")
        qkv = self._linear(x1, prefix + "attn.qkv").reshape(batch, length, 3, 12, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v)
        z = self._linear(z.transpose(1, 2).reshape_as(x), prefix + "attn.proj")
        x = x + z * self.state[prefix + "ls1.gamma"]
        z = self._linear(self._norm(x, prefix + "norm2"), prefix + "mlp.fc1")
        z = self._linear(F.gelu(z), prefix + "mlp.fc2")
        return x + z * self.state[prefix + "ls2.gamma"]


class Verifier:
    def __init__(self, device="cpu"):
        with np.load(HEAD, allow_pickle=False) as data:
            self.coef = data["coef"]
            self.bias = data["bias"]
        if self.coef.shape != (4, DIM * 2) or self.bias.shape != (4,):
            raise ValueError("expected 4 classes and 1536 features")
        self.encoder = Encoder(device)

    def predict(self, image, boxes):
        """输入 PIL 图和绝对 xyxy 框。返回瓶子、瓶盖、罐子、背景分数。"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        probs = np.empty((len(boxes), 4), dtype=np.float32)
        for i in range(0, len(boxes), BATCH):
            crops = [crop(image, box) for box in boxes[i:i + BATCH]]
            logits = self.encoder(crops) @ self.coef.T + self.bias
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs[i:i + BATCH] = exp / exp.sum(axis=1, keepdims=True)
        return probs
