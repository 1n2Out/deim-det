# BRISC2025 三模块全开实验记录

在 DEIM-D-FINE-N（HGNetv2-B0）上同时启用 MS-HG Block、MS-C2f 和 ESCUB，评估三项改动的联合效果。该组在 BRISC2025 测试集上的 COCO mAP50–95 为 **66.20%**，AP50 为 **89.18%**。

## 数据与评估口径

| 划分 | 图像数 | 标注框数 | 无肿瘤图像数 |
|---|---:|---:|---:|
| Train | 4,491 | 3,531 | 960 |
| Val | 500 | 393 | 107 |
| Test | 1,000 | 860 | 140 |

三个前景类别依次为 `glioma`（胶质瘤）、`meningioma`（脑膜瘤）和 `pituitary`（垂体瘤）。`no_tumor` 图像以空框负样本参与训练和评估。Train/Val 按类别分层，以图像 SHA-256 分组，划分种子为 42。训练使用 Train，权重选择使用 Val，最终结果来自 Test。数据分组依据为图像，源数据缺少可靠的患者标识。[数据集与划分说明](../../../datasets/det/brisc2025_detection/README.md)

## 训练设置

| 项目 | 实际设置 |
|---|---|
| 模块开关 | `HGNetv2.use_ms_hg=true`、`HybridEncoder.use_ms_c2f=true`、`HybridEncoder.use_escub=true` |
| 初始化 | `HGNetv2.pretrained=false`，从头训练 |
| 训练轮数与随机种子 | 160 轮，seed 0 |
| 图像与 batch size | 640 × 640，Train/Val/Test 均为 16 |
| 优化器 | AdamW，默认学习率 0.0008，主干学习率 0.0004，默认权重衰减 0.0001 |
| 学习率与增强阶段 | warmup 2,000 个迭代，`flat_epoch=78`，`stop_epoch=148`。Mosaic 和 MixUp 在 `4 ≤ epoch < 78` 时各按 0.5 概率启用。最后 12 轮停用策略控制的增强，保留随机水平翻转 |
| 精度与权重 | FP32，开启 EMA |
| 运行环境 | `hwh-deim`，PyTorch 2.8.0+cu129，Torchvision 0.23.0+cu129，单卡 NVIDIA RTX 6000 Ada Generation |
| 运行日期与设备 | 2026-12-09 在物理 GPU 3 训练，耗时 8 小时 28 分 37 秒。2026-12-10 在物理 GPU 5 测试。两次运行均限用 2 个 CPU 逻辑核，DataLoader `num_workers=0` |

选用验证集 COCO mAP50–95 最高时的 EMA 权重 `best_stg2.pth`。保存事件对应训练日志中从 0 开始编号的 `epoch=154`，该轮 Val 的 mAP50–95、AP50 和 AP75 分别为 **66.76%**、**92.35%**、**74.73%**。第二阶段回读会改变 checkpoint 内的 `last_epoch` 计数，实验轮次以训练日志及 `best_stat.epoch` 为准。[实际训练配置](../../outputs/brisc2025/full/args.json) · [逐轮验证指标](../../outputs/brisc2025/full/log.txt) · [训练控制台日志](../../nohup_logs/brisc2025_full_20261209_103503.log)

## 测试集结果

下表为 COCO bbox 评估，`maxDets=100`。AP50–95 对 IoU 0.50 到 0.95 的十个阈值取平均。

| 类别 | AP50–95 | AP50 | AP75 |
|---|---:|---:|---:|
| **总体** | **66.20%** | **89.18%** | **72.59%** |
| 胶质瘤（254 框） | 56.10% | 78.03% | 61.73% |
| 脑膜瘤（306 框） | 81.88% | 98.74% | 92.04% |
| 垂体瘤（300 框） | 60.62% | 90.77% | 63.99% |

COCO AR@1、AR@10、AR@100 分别为 68.92%、76.55%、84.63%。小、中、大目标的 AP50–95 分别为 47.81%、67.44%、75.84%。[COCO 评估文件](../../outputs/brisc2025/full_eval/eval.pth) · [预测框 JSON](../../outputs/brisc2025/full_eval/pred_bbox.json)

作为补充，测试脚本按 YOLO 口径报告总体 Precision 89.6%、Recall 86.6%、F1 88.0%。COCO AP 与 YOLO 指标应各自注明评估口径。[测试日志](../../nohup_logs/brisc2025_test_full_20261210_092606.log) · [混淆矩阵](../../outputs/brisc2025/full_eval/confusion_matrix.png)

测试入口的 TIDE 读取空分割字段时中断，随后使用相同真实框与预测框按 bbox 模式补跑。TIDE 的主要误差项中，修正定位误差对应的 dAP 最大，为 3.89。[TIDE 摘要](../../outputs/brisc2025/full_eval/tide_result/summary.txt) · [TIDE 图](../../outputs/brisc2025/full_eval/tide_result/full_bbox_summary.png)

## 模型复杂度与测速

训练时可训练参数为 4,012,995。部署融合后的测试模型为 4,006,461 个参数、7.994 GFLOPs、3.908 GMACs。batch size 16 下，单张推理和后处理分别用时 2.0863 ms 和 0.2133 ms，合计吞吐量 434.87 FPS。该测速范围为模型前向和后处理。[测试日志](../../nohup_logs/brisc2025_test_full_20261210_092606.log)

## 与 Baseline 的对照

两组使用相同的数据划分和训练设置，均为 seed 0 的单次实验。三模块全开组在验证集的最高 mAP50–95 高出 0.25 个百分点，在测试集的 mAP50–95 低 0.12 个百分点，AR@100 高出 1.23 个百分点。三类测试 AP50–95 各低 0.27、0.07 和 0.02 个百分点，差值由未四舍五入的指标计算。同型号 GPU 的单次测速中，前向加后处理的吞吐量由 523.32 FPS 降至 434.87 FPS。[Baseline 实验记录](BRISC2025-baseline.md)

## 复现入口与权重

在 `deim-det` 根目录、`hwh-deim` 环境中运行。示例使用新的输出目录，GPU 编号可按实际可用设备设置。[训练配置](../../configs/brisc2025/deim_brisc2025.yml) · [测试配置](../../configs/brisc2025/deim_brisc2025_test.yml)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3
python -u train.py -c configs/brisc2025/deim_brisc2025.yml --seed 0 \
  --output-dir outputs/brisc2025/full_repro \
  -u HGNetv2.use_ms_hg=true HybridEncoder.use_ms_c2f=true HybridEncoder.use_escub=true

python -u train.py -c configs/brisc2025/deim_brisc2025_test.yml --seed 0 --test-only \
  -r outputs/brisc2025/full_repro/best_stg2.pth --output-dir outputs/brisc2025/full_repro \
  -u HGNetv2.use_ms_hg=true HybridEncoder.use_ms_c2f=true HybridEncoder.use_escub=true
```

本次测试权重的 SHA-256 为 `1ddbfca7263cf6583652a2d7a6adda19220223a12802fda8782c30c51d1ea98a`。[测试权重](../../outputs/brisc2025/full/best_stg2.pth)
