# BRISC 2025：DEIM / COCO 检测数据集

源目录：`D:/ZJGSU/ThesisWork/DataSet/brisc2025`。本目录是独立副本，图像逐字节复制，没有修改、移动或链接源数据。

## 标注规则

- 类别为 `0=glioma`、`1=meningioma`、`2=pituitary`；`no_tumor` 是空标注负样本，不是前景类。
- 科研任务采用多类别目标检测，保留每个框的 `category_id`，不合并为单一 `tumor` 类；框的可视化颜色为胶质瘤红色、脑膜瘤绿色、垂体瘤蓝色，并显示类别名称。颜色只影响展示，不改变标注坐标或训练标签。
- 灰度值 **>127** 才视为肿瘤前景。源 PNG 存在低灰度背景噪声，不能用 `mask != 0` 提框。
- 每张阳性图像用完整前景掩膜的一个外接水平框；未删除小连通域、未做形态学处理。语义掩膜不提供独立病灶实例 ID，因此不把连通域直接当成独立肿瘤。
- 框使用原图坐标 COCO `[x,y,width,height]`，右下界为最后一个前景像素加 1，`area=width*height`、`iscrowd=0`。
- 图像没有裁剪、缩放、重编码。只生成检测框，`segmentation=[]`，训练须 `return_masks: false`。

## 划分与复现

| 标注集 | 图像数 | 框数 | 负样本数 |
|---|---:|---:|---:|
| train_original | 5000 | 3933 | 1067 |
| train | 4491 | 3531 | 960 |
| val | 500 | 393 | 107 |
| test | 1000 | 860 | 140 |

- `annotations/instances_train_original.json`：完整原始 train 划分，保留作对照，不推荐与原始 test 直接混用报告泛化结果。
- `annotations/instances_train.json` / `instances_val.json`：从原始 train 按类别分层、按图像 SHA-256 分组划分，验证比例约 10%，随机种子 42。
- 推荐 train/val 在划分前排除了与原始 test 字节级重复的 9 条训练记录；这些图像仍保留在本目录副本及 original 标注中。
- `annotations/instances_test.json`：保持原始 test 不变；训练调参使用 val，不使用 test。
- 推荐 train/val/test 间字节级重复交集为 0。这不代表已排除近重复，也不代表患者级独立；源数据未提供可靠患者 ID。
- `images/train/` 放全部原始训练图像，`images/test/` 放原始测试图像；**val JSON 引用 images/train 中的图像**，无需再复制一套。
- 所有 JSON 的 `file_name` 均相对于本目录的 `images/`，各 loader 的 `img_folder` 应设为该共同根目录。

## 审计文件

- `conversion_report.json`：参数、统计、排除条目和完整性检查结果。
- `validation_report.json`：本次额外独立复核结果；用 Pillow 阈值查表与 `getbbox` 复核全部 4,793 张阳性掩膜，检查四份 COCO 标注及推荐划分间重复交集。转换脚本的 10 项测试通过；本次未运行模型训练。
- `split_manifest.csv`：每张图像的原始/推荐划分、类别、来源、掩膜、框坐标和校验和。
- `duplicate_groups.json`：相同字节图像分组，包含原始 train/test 重复与组内重复。
- `source_files.sha256`：转换前原始目录全部文件的校验和；转换后重新校验，确认文件清单与内容均未变化。
- `converted_images.sha256`：独立副本的图像校验和，逐一与源图像核对。
- `preview.png` / `preview_samples.json`：有生成预览时，展示各类在 train/val/test 的图像、掩膜前景与框。

## 当前项目中的训练入口

共享数据位于工作区的 `datasets/det/brisc2025_detection/`。训练和测试从 `deim-det` 项目根目录运行，通过 `../datasets/det/brisc2025_detection/` 使用同一套标注与图像。

```text
python train.py -c configs/brisc2025/deim_brisc2025.yml --seed 42
python train.py -c configs/brisc2025/deim_brisc2025_test.yml --test-only -r <训练所得权重路径>
```

训练入口采用 DEIM-D-FINE-N（HGNetv2-B0），默认启用 MS-HG Block、MS-C2f 和 ESCUB。完整方案、基线及消融统一使用同一训练配置。更换数据位置时同时调整 `configs/dataset/brisc2025_detection.yml` 与 `configs/brisc2025/deim_brisc2025_test.yml`。模块开关及测试说明见 `docs/MS模块消融实验.md`。

数据来源及引用请沿用原 BRISC 2025 的论文与数据使用条款。本转换不改变其授权。
