# BRISC2025 五模型检测对比实验

2026-12-19 汇总。使用五组已完成实验的测试集预测统一复算 COCO bbox 指标，未重新训练或推理。

**RT-DETRv3-R18 的测试集 mAP50–95 最高（66.90%），本文模型的 AR@100 最高（84.63%）。** 本文模型的 mAP50–95 为 66.20%，在五组中排第四，较 DEIM-D-FINE-N 基线低 0.12 个百分点，较 RT-DETRv3-R18 低 0.70 个百分点。各模型均为单次训练结果，未估计跨随机种子的波动。

## 测试集总体结果

使用 [BRISC2025 测试标注](../../dataset/brisc2025_detection/annotations/instances_test.json) 中的全部 1,000 张图像，其中 860 张各含一个真实框，140 张无框。各模型保留原有后处理，评估使用全部导出的预测。YOLO11n 的预测文件有 867 个图像 ID，其余 133 张按空预测计入。下表单位为 %，粗体标出各列最高值。

| 模型 | mAP50–95 | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|
| YOLO11n | 65.76 | **90.03** | 71.45 | 74.76 |
| DEIMv2-N | 66.82 | 89.70 | 71.92 | 83.56 |
| RT-DETRv3-R18 | **66.90** | 89.15 | 72.66 | 82.27 |
| DEIM-D-FINE-N | 66.32 | 89.30 | **72.68** | 83.41 |
| **本文模型** | 66.20 | 89.18 | 72.59 | **84.63** |

按 `pycocotools.COCOeval` 的 bbox 口径，目标面积范围为全部，`maxDets=100`。mAP50–95 和 AR@100 均在 IoU 0.50 至 0.95 之间按 0.05 步长取平均。AR@100 衡量该检测数量上限下的平均召回率，不能据此推断某一置信度下的漏检数。相对基线，本文模型 AR@100 提高 1.23 个百分点，差值按未舍入值计算。

## 分类别 AP50–95

单位为 %，列名括号内为真实框数。胶质瘤的最高 AP 来自 DEIMv2-N，脑膜瘤来自 RT-DETRv3-R18，垂体瘤来自 YOLO11n。

| 模型 | 胶质瘤（254） | 脑膜瘤（306） | 垂体瘤（300） |
|---|---:|---:|---:|
| YOLO11n | 53.80 | 81.45 | **62.02** |
| DEIMv2-N | **57.03** | 81.93 | 61.51 |
| RT-DETRv3-R18 | 57.00 | **82.62** | 61.08 |
| DEIM-D-FINE-N | 56.37 | 81.95 | 60.64 |
| **本文模型** | 56.10 | 81.88 | 60.62 |

## 与论文图一致的固定阈值统计

在全部 1,000 张图上保留置信度 ≥ 0.50 的框。匹配要求类别相同且 IoU ≥ 0.50，每个真实框只匹配一次。未匹配的预测框计为 FP，未匹配的真实框计为 FN。此阈值仅用于本节与下方展示图。

| 模型 | 正确检出 TP | 误检 FP | 漏检 FN |
|---|---:|---:|---:|
| YOLO11n | 733 | 80 | 127 |
| DEIMv2-N | 773 | 90 | 87 |
| RT-DETRv3-R18 | 777 | 110 | 83 |
| DEIM-D-FINE-N | 773 | 99 | 87 |
| **本文模型** | 765 | 100 | 95 |

该阈值下，本文模型比基线多 1 个误检、8 个漏检。不同模型的置信度分布存在差异，以上计数仅适用于这一阈值。[逐图统计表](../../outputs/brisc2025/visual_comparison/per_image_metrics.csv)

## 论文定性对比图（6×6）

![六个案例的真实框与五个模型的检测结果](../图片/多模型对比/paper/recommended_6x6.png)

[局部放大 PDF](../图片/多模型对比/paper/recommended_6x6.pdf) · [完整视野 PDF](../图片/多模型对比/paper/recommended_6x6_full.pdf) · [无数值 PDF](../图片/多模型对比/paper/recommended_6x6_clean.pdf) · [原图坐标、置信度与裁剪范围](../图片/多模型对比/selected.csv)

每行使用同一张图、相同裁剪范围与缩放比例。红、绿、蓝分别对应胶质瘤、脑膜瘤、垂体瘤，虚线表示第二个预测框。下表按图中顺序列出同类预测框与 GT 的最大 IoU。无框表示没有预测达到显示阈值，0.000 表示有同类预测框但与 GT 无交集。

| 图像 ID | 类别 | YOLO11n | DEIMv2-N | RT-DETRv3-R18 | DEIM-D-FINE-N | 本文模型 |
|---|---|---:|---:|---:|---:|---:|
| 5414 | 脑膜瘤 | 0.745 | 0.908 | 0.951 | 0.952 | **0.968** |
| 5533 | 脑膜瘤 | 0.874 | 0.881 | 0.839 | 0.877 | **0.941** |
| 5162 | 胶质瘤 | 0.446 | 0.861 | **0.950** | 0.894 | 0.931 |
| 5177 | 胶质瘤 | 0.758 | 0.000 | 0.808 | 0.773 | **0.862** |
| 5746 | 垂体瘤 | 无框 | 0.640 | 0.831 | 0.805 | **0.924** |
| 5879 | 垂体瘤 | 0.774 | 0.839 | 0.780 | 0.822 | **0.892** |

- **定位差异**　在 5414 上，YOLO11n、DEIMv2-N 和本文模型的预测框上边缘分别比 GT 低约 40、12 和 4 个原图像素。5533 和 5879 上，本文模型 IoU 分别比最优对照高 0.060 和 0.054。
- **重复框和未匹配框**　5162 的 GT 以单框包围全部标注前景。YOLO11n 输出两个局部框，均未达到匹配阈值。DEIMv2-N 有一个重复框。RT-DETRv3-R18 的 IoU 比本文模型高 0.019。5177 上，DEIMv2-N 的框与 GT 无交集，RT-DETRv3-R18 多输出一个框。
- **显示阈值的影响**　5746 上，YOLO11n 没有保留框，本文模型的置信度为 0.574，IoU 为 0.924。改变阈值可能改变该图的检出情况。

**选例范围。** 筛选要求本文模型无误检、无漏检，且 IoU 不低于 YOLO11n、DEIMv2-N 和 DEIM-D-FINE-N。允许全测试集 mAP50–95 最高的 RT-DETRv3-R18 超出本文模型至多 0.03。共有 166 个图像 ID 入选，其中 122 个满足本文模型 IoU 不低于全部对照，44 个仅 RT-DETRv3-R18 略高。最终每类选两例。图中五例本文模型 IoU 最高，这一比例受定向选例影响，不能用于估计全测试集表现。[筛选明细](../图片/多模型对比/ranked_cases.csv) · [筛选脚本](../图片/多模型对比/screen.py)

## 实验设置与结果来源

按 [数据划分说明](../../../datasets/det/brisc2025_detection/README.md)，训练、验证、测试分别使用 4,491、500、1,000 张图像。五组均从头训练 160 轮，seed 为 0，使用 AdamW、EMA、批大小 16，测试输入尺寸为 640 × 640。各模型沿用自己的训练配置和后处理。YOLO11n 使用等比缩放补边和 NMS，其他模型沿用各自的检测后处理。验证集用于选权重，表中轮次统一从 1 开始，DEIM 系列与 RT-DETRv3 的日志 epoch 已加 1。

| 模型 | 最佳轮次 | 验证集 mAP50–95 | 测试权重 | 测试预测与日志 |
|---|---:|---:|---|---|
| YOLO11n | 142 | 66.00% | [best_fp32.pt](../../../ultralytics-yolo11-main/outputs/brisc2025/yolo11n/weights/best_fp32.pt) | [预测](../../../ultralytics-yolo11-main/outputs/brisc2025/yolo11n_test/predictions.json) · [日志](../../../ultralytics-yolo11-main/nohup_logs/yolo11n.test.log) |
| DEIMv2-N | 160 | 68.11% | [best_stg2.pth](../../outputs/brisc2025/deimv2_hgnetv2_n/best_stg2.pth) | [预测](../../outputs/brisc2025/deimv2_hgnetv2_n_eval/pred_bbox.json) · [日志](../../nohup_logs/deimv2_n_brisc2025_20261218_215040_test.log) |
| RT-DETRv3-R18 | 153 | 67.85% | [best_stg2.pth](../../outputs/brisc2025/rtdetrv3_r18/best_stg2.pth) | [预测](../../outputs/brisc2025/rtdetrv3_r18_eval/pred_bbox.json) · [日志](../../nohup_logs/r18_test_20261216.log) |
| DEIM-D-FINE-N | 155 | 66.51% | [best_stg2.pth](../../outputs/brisc2025/baseline/best_stg2.pth) | [预测](../../outputs/brisc2025/baseline_eval/pred_bbox.json) · [日志](../../nohup_logs/brisc2025_test_baseline_20261210_092606.log) |
| 本文模型 | 155 | 66.76% | [best_stg2.pth](../../outputs/brisc2025/full/best_stg2.pth) | [预测](../../outputs/brisc2025/full_eval/pred_bbox.json) · [日志](../../nohup_logs/brisc2025_test_full_20261210_092606.log) |

[基线实验](BRISC2025-baseline.md) 的三个模块开关均关闭。[本文模型](BRISC2025-full.md) 在同一基线上启用 MS-HG Block、MS-C2f 和 ESCUB。DEIMv2 的附加 TIDE 分析报错，本记录未使用 TIDE 数值。五组预测文件的 SHA-256 和复算的总体 AP、AP50、AP75 均与 [COCO 汇总表](../图片/多模型对比/coco_test.csv) 一致。

按 [复现说明](../图片/多模型对比/README.md) 运行 [verify.py](../图片/多模型对比/verify.py)、[screen.py](../图片/多模型对比/screen.py) 和 [draw.py](../图片/多模型对比/draw.py) 可重建汇总表、逐图统计与图稿。AR@100 取 COCOeval 的 `stats[8]`，分类别 AP50–95 取 `eval["precision"][:, :, k, 0, 2]` 中有效值的均值，类别索引 k 依次对应胶质瘤、脑膜瘤和垂体瘤。
