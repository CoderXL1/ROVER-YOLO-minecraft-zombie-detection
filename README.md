# Minecraft 僵尸与僵尸村民检测

## 1　任务和素材

从 Minecraft Java 版 PVE 实战录屏中定位僵尸和僵尸村民，输出实例框、类别名与置信度。两类各自包含成年和幼年形态。溺尸、尸壳、僵尸马、其他生物、小地图与字幕都视为背景。

在 macOS 上录制 7 段游戏画面，共 8 分 16 秒，涵盖夜间草原、树林、水边、沙漠村庄和熔岩地形。原始画面为 3644 × 2368，抽帧使用等比例缩小的 H.264 视频，1920 × 1248、30 fps。第一轮在第 2 秒起每隔 4 秒抽帧，共得到 125 张，保留 83 张。再从原录像选取 32 张可辨认的正例，补充不同距离和装束的僵尸村民。文件名含录像编号及从零开始的 30 fps 帧序号。

## 2　标注与划分

| 集合 | 来源 | 帧数 | 有目标 / 负样本 | 普通僵尸框 | 僵尸村民框 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练 | game05、06、07 | 69 | 41 / 28 | 60 | 41 |
| 验证 | game04 | 21 | 11 / 10 | 22 | 7 |
| 测试 | game01、02、03 | 25 | 12 / 13 | 24 | 11 |
| 合计 | 7 段 | 115 | 64 / 51 | 106 | 59 |

青色框表示普通僵尸，橙色框表示僵尸村民。最后一张中的尸壳是负样本。

![四个标注示例](docs/labels.jpg)

## 3　环境与训练

在 Apple Silicon Mac 上使用 pyenv 的 Python 3.12.13 和隔离虚拟环境，PyTorch 2.14.0、torchvision 0.29.0。训练和推理都使用 CPU。两种网络都从随机权重训练。

* **YOLOv3-tiny** 按 Darknet 的卷积、池化、路由、上采样与双检测头配置用 PyTorch 实现。
* **轻量网格检测器** 采用 YOLOv1 的单阶段网格预测思路，自行设计卷积网络。三个特征尺度融合，在 stride 8 上每格输出一个框、目标性和两个类别分数。
* **数据增强** 包括翻转、裁剪、亮度和色彩扰动。`--paste` 会从训练图的标注框中提取目标前景，贴到已确认的训练负样本上。

以下命令从仓库根目录运行，系统需有 FFmpeg 和 ffprobe。

```sh
pyenv local 3.12.13
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

复现两组发布权重：

```sh
python scripts/grid_yolo.py --data dataset --output reproduce/grid --epochs 140 --imgsz 640 --batch 8 --threads 5 --paste
python scripts/tiny_yolo.py --data dataset --output reproduce/tiny --epochs 120 --imgsz 512 --batch 6 --threads 4 --paste
python scripts/export_checkpoint.py reproduce/tiny/best.pt reproduce/tiny-fp16.pt
```

发布的 YOLOv3-tiny 检查点以 FP16 存储，载入后用 FP32 推理；轻量模型按 FP32 保存。固定随机种子为 42。

## 4　验证与独立测试

| 模型与增强 | 输入宽度 | 轮数 | 最佳轮 | 验证集 mAP50 |
| --- | ---: | ---: | ---: | ---: |
| 轻量网格 | 384 | 90 | 76 | 32.2% |
| 轻量网格＋前景粘贴 | 384 | 90 | 71 | 35.0% |
| 轻量网格＋前景粘贴 | 640 | 140 | 130 | 47.1% |
| YOLOv3-tiny＋前景粘贴 | 384 | 45 | 35 | 11.9% |
| YOLOv3-tiny＋前景粘贴 | 512 | 120 | 107 | 35.9% |

选择 **轻量网格检测器** 作为主要展示模型。独立测试上 YOLOv3-tiny 的 mAP50 较高，轻量模型的召回较高。

| 测试结果（25 张） | Precision | Recall | mAP50 / AP50 | mAP50-95 / AP50-95 |
| --- | ---: | ---: | ---: | ---: |
| 轻量网格，两类平均 | 43.5% | 47.0% | 36.1% | 11.8% |
| YOLOv3-tiny，两类平均 | 62.7% | 39.0% | 40.3% | 12.6% |
| 轻量网格检测器，普通僵尸 | 64.0% | 66.7% | 59.9% | 18.0% |
| 轻量网格检测器，僵尸村民 | 23.1% | 27.3% | 12.3% | 5.6% |

![训练曲线](runs/grid/results.png)

[标准 YOLOv3-tiny 权重](runs/tiny/best.pt) · [轻量网格权重](runs/grid/best.pt) · [YOLOv3-tiny 测试与验证明细](runs/tiny/evaluation/metrics.json) · [轻量网格测试与验证明细](runs/grid/evaluation/metrics.json) · [测试混淆矩阵](runs/grid/evaluation/test/confusion_matrix.png) · [验证 PR 曲线](runs/grid/evaluation/val/pr_curve.png)

## 5　推理与误差分析

[测试录像输入](videos/game03_015416.mp4) · [轻量模型推理视频](runs/grid/game03_prediction.mp4) · [YOLOv3-tiny 推理视频](runs/tiny/game03_prediction.mp4)

展示录像完整保留第 3 段的约 48.8 秒，1280 × 832、15 fps。测试指标使用数据集里的 1920 × 1248 静态抽帧，视频单独逐帧推理，缩放和编码可能令个别框有差异。

![推理截图](runs/grid/prediction_18s.jpg)

例如，在第 3 段约 18 秒，轻量模型找到了左侧僵尸村民及两个普通僵尸，但在右边普通僵尸旁多报了一个僵尸村民。第 16 秒侧面僵尸村民的预测框偏窄，草地边缘出现误报。多人重叠和远处仅有十几个像素的个体经常漏检。测试中普通僵尸检出 16/24 个，僵尸村民只检出 3/11 个。

复现主要模型的评测、曲线与推理：

```sh
python scripts/detection_eval.py --data dataset --weights runs/grid/best.pt --out reproduce/evaluation --score-floor 0.001
python scripts/plot_history.py --history runs/grid/history.csv --out reproduce/results.png
python scripts/infer_test_video.py --data dataset --weights runs/grid/best.pt --metrics reproduce/evaluation/metrics.json --source videos/game03_015416.mp4 --out reproduce/game03_prediction.mp4
```

初始抽帧使用 `python scripts/extract_frames.py candidate_frames compressed/*.mp4`。

## 6. Bash 阅读练习

见 [bash/train.sh](bash/train.sh).
