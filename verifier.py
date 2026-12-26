"""离线二次分类。从原图裁切候选，类别顺序为瓶子、瓶盖、罐子、背景。"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
OUT = ROOT
BACKBONE = OUT / "dinov2_vits14_pretrain.pth"
BACKBONE_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
HEAD = OUT / "verifier.npz"
GRID = 16
SIDE = GRID * 14
BATCH = 32


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def crop(image, box):
    """保留少量上下文。为每个 patch 计算与原候选框相交的面积权重。"""
    xyxy = np.asarray(box, dtype=np.float64)
    if xyxy.shape != (4,) or not np.isfinite(xyxy).all():
        raise ValueError("expected a finite xyxy box")
    lo, hi = np.clip(xyxy.reshape(2, 2), 0, image.size)
    size = hi - lo
    if np.any(size <= 0):
        raise ValueError("box has no area inside image")
    center = (lo + hi) / 2
    span = np.maximum(size * 1.36, size.max() * 1.05)
    left = np.maximum(0, center - span / 2)
    right = np.minimum(image.size, center + span / 2)
    region = image.resize((SIDE, SIDE), Image.Resampling.BICUBIC, box=(*left, *right))
    begin, end = (np.stack((lo, hi)) - left) * GRID / (right - left)
    idx = np.arange(GRID)[:, None]
    wx, wy = np.maximum(0, np.minimum(idx + 1, end) - np.maximum(idx, begin)).T
    mask = np.outer(wy, wx).astype(np.float32).ravel()
    return np.asarray(region), mask / mask.sum()


class Encoder:
    """冻结的 DINOv2 ViT-S/14，只执行 224×224 无 register 的前向。"""
    def __init__(self, device):
        self.device = torch.device(device)
        if sha(BACKBONE) != BACKBONE_SHA:
            raise ValueError("DINOv2 checksum mismatch")
        weights = torch.load(BACKBONE, map_location="cpu", weights_only=True)
        self.state = {k: v.to(self.device) for k, v in weights.items()}
        self.mean = torch.tensor([.485, .456, .406], device=self.device)
        self.std = torch.tensor([.229, .224, .225], device=self.device)
        pos = self.state["pos_embed"]
        patch = pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37)
        # 原版无 register 模型的插值偏移量为 0.1。
        patch = F.interpolate(patch, scale_factor=(GRID + .1) / 37,
                              mode="bicubic", align_corners=False)
        self.pos = torch.cat((pos[:, :1], patch.flatten(2).transpose(1, 2)), dim=1)

    def _norm(self, x, name):
        return F.layer_norm(x, (384,), self.state[name + ".weight"],
                            self.state[name + ".bias"], eps=1e-6)

    def _linear(self, x, name):
        return F.linear(x, self.state[name + ".weight"], self.state[name + ".bias"])

    def _block(self, x, prefix):
        b, n, _ = x.shape
        x1 = self._norm(x, prefix + "norm1")
        qkv = self._linear(x1, prefix + "attn.qkv").reshape(b, n, 3, 6, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v)
        z = self._linear(z.transpose(1, 2).reshape(b, n, 384), prefix + "attn.proj")
        x = x + z * self.state[prefix + "ls1.gamma"]
        z = self._linear(self._norm(x, prefix + "norm2"), prefix + "mlp.fc1")
        z = self._linear(F.gelu(z), prefix + "mlp.fc2")
        return x + z * self.state[prefix + "ls2.gamma"]

    @torch.inference_mode()
    def __call__(self, crops):
        images, masks = zip(*crops)
        pixels = torch.as_tensor(np.stack(images), device=self.device)
        pixels = ((pixels.float() / 255 - self.mean) / self.std).permute(0, 3, 1, 2)
        weights = torch.as_tensor(np.stack(masks), device=self.device)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            x = F.conv2d(pixels, self.state["patch_embed.proj.weight"],
                         self.state["patch_embed.proj.bias"], stride=14)
            cls = self.state["cls_token"].expand(len(crops), -1, -1)
            x = torch.cat((cls, x.flatten(2).transpose(1, 2)), dim=1) + self.pos
            for i in range(12):
                x = self._block(x, f"blocks.{i}.")
            tokens = self._norm(x, "norm").float()
        pooled = (tokens[:, 1:] * weights.unsqueeze(-1)).sum(dim=1)
        features = torch.cat((F.normalize(tokens[:, 0]), F.normalize(pooled)), dim=1)
        return features.cpu().numpy()


class Verifier:
    def __init__(self, device="cpu"):
        with np.load(HEAD, allow_pickle=False) as data:
            self.coef = data["coef"]
            self.bias = data["bias"]
        if self.coef.shape != (4, 768) or self.bias.shape != (4,):
            raise ValueError("expected 4 classes and 768 features")
        self.encoder = Encoder(device)

    def predict(self, image, boxes):
        """输入 PIL RGB 原图和绝对 xyxy 框，返回同顺序的 (N, 4) 概率。"""
        if image.mode != "RGB":
            image = image.convert("RGB")
        probs = np.empty((len(boxes), 4), dtype=np.float32)
        for i in range(0, len(boxes), BATCH):
            crops = [crop(image, box) for box in boxes[i:i + BATCH]]
            logits = self.encoder(crops) @ self.coef.T + self.bias
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs[i:i + BATCH] = exp / exp.sum(axis=1, keepdims=True)
        return probs
