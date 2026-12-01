# Minecraft 僵尸与僵尸村民检测

## 1　任务和素材

从 Minecraft Java 版 PVE 实战录屏中定位普通僵尸和僵尸村民，输出实例框、类别名与置信度。两类各自包含成年和幼年形态。溺尸、尸壳、僵尸马、其他生物、小地图与字幕都视为背景。

玩家在 macOS 上录制 7 段游戏画面，共 8 分 16 秒，涵盖夜间草原、树林、水边、沙漠村庄和熔岩地形。原始画面为 3644 × 2368，抽帧使用等比例缩小的 H.264 视频，1920 × 1248、30 fps。第一轮在第 2 秒起每隔 4 秒抽帧，共得到 125 张，保留 83 张。再从原录像选取 32 张可辨认的正例，补充不同距离和装束的僵尸村民。文件名含录像编号及从零开始的 30 fps 帧序号。

## 2　标注与划分

视觉 AI 分工框选目标，需要时提亮预览、放大原图或回看相邻帧辨认。只有可确认的负样本才保留空标签。42 张含暂停菜单、严重遮挡、过小或疑难目标的候选帧排除在数据集之外。检查者对每段录像随机抽取 3 张进行独立观察并复看叠框，另对 13 个可辨认目标重新画框。重画框与初标的同类框 IoU 中位数为 0.887。这是 AI 复核的一致性，未建立人工专家金标准。

| 集合 | 来源 | 帧数 | 有目标 / 负样本 | 普通僵尸框 | 僵尸村民框 |
| --- | --- | ---: | ---: | ---: | ---: |
| 训练 | game05、06、07 | 69 | 41 / 28 | 60 | 41 |
| 验证 | game04 | 21 | 11 / 10 | 22 | 7 |
| 测试 | game01、02、03 | 25 | 12 / 13 | 24 | 11 |
| 合计 | 7 段 | 115 | 64 / 51 | 106 | 59 |

地形相近的前三段统一预留做测试。同一段录像及其补抽帧始终在同一个集合。每张图片与同名 YOLO 标签一一对应，标签格式是 `class_id x_center y_center width height`，坐标按原图宽高归一化。类别 0 对应 `zombie`，类别 1 对应 `zombie_villager`。逐帧来源、时间、框数和复核记录见 [数据清单](dataset/manifest.csv)。

青色框表示普通僵尸，橙色框表示僵尸村民。最后一张中的尸壳是负样本。示例图已提亮，数据集保留原抽帧亮度。

![四个标注示例](docs/labels.jpg)

## 3　环境与训练

在 Apple Silicon Mac 上使用 pyenv 的 Python 3.12.13 和隔离虚拟环境，PyTorch 2.14.0、torchvision 0.29.0。该执行环境的 PyTorch 未检测到可用 MPS，训练和推理都使用 CPU。标注、训练与测试均使用本项目录像。由于官方 YOLO11 权重及安装包下载受限，两种网络都从随机权重训练。

* **YOLOv3-tiny** 按 Darknet 的卷积、池化、路由、上采样与双检测头配置用 PyTorch 实现。每个尺度使用 3 个 anchor，每个输出头有 21 个通道。适配包括矩形输入、按训练框拟合的 6 个 anchor、AdamW、focal objectness 和平滑的框回归损失。[原始 cfg](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg)
* **轻量网格检测器** 采用 YOLOv1 的单阶段网格预测思路，自行设计卷积网络。三个特征尺度融合，在 stride 8 上每格输出一个框、目标性和两个类别分数。该变体含约 19.7 万个参数。[YOLO 原论文](https://arxiv.org/abs/1506.02640)
* 共享的训练增强包括翻转、裁剪、亮度和色彩扰动。`--paste` 仅从训练图的标注框提取目标前景，贴到已确认的训练负样本上。输入各阶段均应用相同的提亮曲线。验证集用于选权重和确定阈值，测试集仅作最终评估与展示。

以下命令从仓库根目录运行，系统需有 FFmpeg 和 ffprobe。已有对应依赖的 pyenv 环境可直接创建带 `--system-site-packages` 的 venv。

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

发布的 YOLOv3-tiny 检查点以 FP16 存储，载入后用 FP32 推理，报告指标由实际分发的检查点产生。轻量模型按 FP32 保存。固定随机种子为 42；不同 PyTorch 版本及 CPU 并行实现可能产生细微差异。

## 4　验证与独立测试

每次训练保存验证 mAP50 最高的轮次。在运行下表所列配置之前已固定录像级划分。表中的验证值取自逐轮日志；主要展示模型根据验证集选择。

| 模型与增强 | 输入宽度 | 轮数 | 最佳轮 | 验证 mAP50 |
| --- | ---: | ---: | ---: | ---: |
| 轻量网格 | 384 | 90 | 76 | 32.2% |
| 轻量网格＋前景粘贴 | 384 | 90 | 71 | 35.0% |
| 轻量网格＋前景粘贴 | 640 | 140 | 130 | 47.1% |
| YOLOv3-tiny＋前景粘贴 | 384 | 45 | 35 | 11.9% |
| YOLOv3-tiny＋前景粘贴 | 512 | 120 | 107 | 35.9% |

选择 **轻量网格检测器** 作为主要展示模型。独立测试上 YOLOv3-tiny 的 mAP50 较高，轻量模型的召回较高。保留验证集选型，并同时提供两者的测试输出。轻量模型的阈值在验证集上按两类宏平均 F1 选择，为 0.2186。每个模型独立在验证集选阈值，再固定用于它自己的测试与视频。NMS IoU 为 0.5。Precision、Recall 以同类预测和标注的一对一匹配计算，IoU 至少 0.5；AP 使用置信度排序与 101 点插值，mAP50-95 汇总 0.50 到 0.95 的十个 IoU 阈值。总体按类别宏平均。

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

在第 3 段约 18 秒，轻量模型找到了左侧僵尸村民及两个普通僵尸，也在右边普通僵尸旁多报了一个僵尸村民。第 16 秒侧面村民的预测框偏窄，草地边缘出现误报。多人重叠和远处仅有十几个像素的个体经常漏检。测试中普通僵尸检出 16/24 个，僵尸村民只检出 3/11 个。下一轮优先补拍不同光照下村民的侧面、遮挡和职业装束，并增加草地、溺尸与尸壳的干扰样本。

测试集只有 25 张，其中同一段交战有多张相关抽帧，且含按目标可辨认程度补选的画面。评估反映这批预留素材的效果；录像中被排除的极端遮挡帧也不计入静态测试分数。

复现主要模型的评测、曲线与推理：

```sh
python scripts/detection_eval.py --data dataset --weights runs/grid/best.pt --out reproduce/evaluation --score-floor 0.001
python scripts/plot_history.py --history runs/grid/history.csv --out reproduce/results.png
python scripts/infer_test_video.py --data dataset --weights runs/grid/best.pt --metrics reproduce/evaluation/metrics.json --source videos/game03_015416.mp4 --out reproduce/game03_prediction.mp4
```

初始抽帧使用 `python scripts/extract_frames.py candidate_frames compressed/*.mp4`，另选帧的精确时间和帧号可查数据清单。仓库已包含划分后的完整数据。Bash 阅读练习保留了题目原命令及逐行中文注释，供阅读，请勿整段执行。[bash/train.sh](bash/train.sh)
