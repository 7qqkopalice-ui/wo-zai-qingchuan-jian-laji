# 我在晴川捡垃圾

在户外照片里框出**瓶子、瓶盖、罐子**，输出类别、分数和位置。只检测这三类物品，无法判断它们是否已被丢弃。想快速试一张图可用 D，想减少漏检可用 D+ 均衡，有人逐框复查时再试高召回。

## 选哪个模型？

| 模式 | 检测权重 | 每张照片的处理方式 | 检测器参数量 |
|---|---|---|---:|
| A | `M0_42.pt` | YOLOv8s，640 整图 | 11,136,761 |
| B | `M1_42.pt` | 增加 P2 小目标分支，640 整图 | 11,671,228 |
| C | 同 A | 整图 + 4 个重叠切片 | 11,136,761 |
| D | 同 B | 整图 + 4 个重叠切片 | 11,671,228 |
| D+ 均衡 / 高召回 | `M1_44.pt`、`M1_960.pt`、`M1_1280.pt` | 640、960、1280 三种尺度共 20 个视图，融合后复核 | 35,013,684 |

A/C 和 B/D 分别共享权重。P2 保留步长为 4 的高分辨率特征，切片让远处的物体在输入中占更多像素。切片结果会映射回原图并去重。

D+ 还用两个冻结的 DINOv2 特征提取器区分前景和背景。随仓库提供的两个训练头为 `verifier.npz`（3,076 个参数）和 `context.npz`（6,148 个参数），它们和冻结主干均未计入表里的检测器参数量。两种模式共用全部权重，区别是常规目标 / 小目标的筛选阈值，均衡为 0.44 / 0.28，高召回为 0.38 / 0.22。分数用于排序，并非识别正确的概率。

## 运行一张图片

下载并解压仓库，在含 `predict.py` 的目录打开终端。推荐 Python 3.12。以下是本项目使用的版本，GPU 用户可先按 [PyTorch 安装说明](https://pytorch.org/get-started/locally/) 选择匹配的 CUDA 版本。

```bash
python -m pip install torch==2.9.1 torchvision==0.24.1
python -m pip install ultralytics==8.3.228 numpy==1.26.4 Pillow==10.4.0 opencv-python==4.11.0.86
python predict.py photo.jpg --mode D
```

将 `photo.jpg` 换成自己的照片，`--mode` 可选 `A`、`B`、`C`、`D`。默认用 CPU，有可用 NVIDIA 显卡时可加 `--device 0`。结果保存在 `results/`，包括标框图片和 JSON。坐标为按照片方向校正后的原图像素，顺序为左、上、右、下。重跑可用 `--out results2` 另存。

**仅 D+ 需要额外下载**以下两份 [DINOv2](https://github.com/facebookresearch/dinov2) 官方权重，保留文件名并放在 `predict.py` 旁边。程序加载前会核对 SHA-256。D+ 计算量较大，建议用 GPU。

- [dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
- [dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)

```bash
python predict.py photo.jpg --mode balanced
python predict.py photo.jpg --mode recall
```

## 效果和取舍

历史评测使用 [TACO](https://github.com/pedropro/TACO) 的三类目标划分，测试集 224 张、146 个标注，其中 54 个小目标。按同类别、IoU ≥ 0.5 一对一匹配。小目标指长边缩放至 640 后框面积小于 32 × 32 像素的目标。

| 模式 | 整体召回率 | 小目标召回率 | 精确率 | 误报框 |
|---|---:|---:|---:|---:|
| D | 52.05% | 38.89% | 36.71% | 131 |
| D+ 均衡 | 77.40% | 72.22% | 64.94% | 61 |
| D+ 高召回 | 79.45% | 74.07% | 55.77% | 92 |

在这批图上，高召回比均衡多找到 3 个目标，也多出 31 个误报框。不同光照、遮挡和拍摄距离会影响结果。这些数字来自原有固定配置评测，不能直接外推到新场景。

## 用自己的数据继续训练

1. 按拍摄场景分开训练集、验证集和测试集，避免相邻帧跨集合。优先补充漏掉的小瓶盖、遮挡物以及容易误报的背景。
2. 准备 YOLO 检测格式。每张图片对应同名 `.txt`，每行是 `类别编号 中心x 中心y 宽 高`，四个坐标按图宽高归一化。新建 `data.yaml`，将示例路径改为数据集绝对路径。

```yaml
path: /path/to/dataset
train: images/train
val: images/val
test: images/test
names: [Bottle, Bottle cap, Can]
```

3. 标签放在对应的 `labels/train`、`labels/val` 和 `labels/test`。从已有权重小学习率微调，例如更新 D+ 的 960 分支：

```bash
yolo detect train model=M1_960.pt data=data.yaml imgsz=960 epochs=30 batch=4 optimizer=AdamW lr0=0.0001 cos_lr=True warmup_epochs=2 device=0 project=runs name=finetune960
```

这是一套微调起点，显存不足时先减小 batch。训练 A/C 或 B/D 时分别换成 `M0_42.pt` 或 `M1_42.pt` 并设 `imgsz=640`。发布权重只保留训练好的模型，未带优化器状态，请新建训练任务，勿用 `resume=True`。

4. 在独立副本中用新生成的 `weights/best.pt` 替换相应分支做比较。D+ 只微调单个检测器不会更新两个复核头。保持三类编号顺序，先在验证集检查整条流程的召回率和误报，按需调整 `protocol.py` 中的阈值，再用留出的测试集评估。

模型结构见 `M0.yaml` 和 `M1.yaml`，基于 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。请遵守上游模型、代码和数据各自的许可。仅加载可信来源的模型文件，可用 `SHA256SUMS` 核对下载完整性。
