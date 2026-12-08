# torch_inf.py 图图多模态推理使用说明

脚本位置：

```bash
tools/inference/mutilmodality/torch_inf.py
```

这个脚本用于图图多模态模型推理。输入包含两部分：

- RGB 图片：普通可见光图片。
- 第二模态：可以是 `.npy/.npz` 文件，也可以是图片文件。

脚本会输出带检测框、分割 mask 或旋转框的可视化图片。

## 1. 支持的任务

当前脚本支持三类图图多模态任务：

| 任务 | 配置示例 | 第二模态参数 |
| --- | --- | --- |
| 目标检测 | `tools/tests/dfine-mm-ov.yml` | `-i-npy` 或 `-i-png` |
| 实例分割 | `tools/tests/dfine-seg-mm-ov.yml` | `-i-npy` 或 `-i-png` |
| 旋转目标检测 | `tools/tests/dfine-obb-mm-ov.yml` | `-i-npy` 或 `-i-png` |

说明：

- 三类任务都可以使用 `.npy/.npz` 第二模态，也可以使用图片格式第二模态。
- 使用 `.npy/.npz` 第二模态时写 `-i-npy`。
- 使用图片格式第二模态时写 `-i-png`。
- 下面的命令示例只是按当前测试数据路径演示：目标检测和实例分割示例使用 `-i-npy`，旋转目标检测示例使用 `-i-png`。
- `-i-npy` 和 `-i-png` 二选一，不能同时写。

## 2. 基本命令格式

在项目根目录运行：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c 配置文件.yml \
  -r 权重文件.pth \
  -i-rgb RGB图片或文件夹 \
  -i-npy 第二模态npy/npz文件或文件夹 \
  -o 输出目录 \
  -d 0 \
  -t 0.2
```

如果第二模态是图片，把 `-i-npy` 换成 `-i-png`：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c 配置文件.yml \
  -r 权重文件.pth \
  -i-rgb RGB图片或文件夹 \
  -i-png 第二模态图片或文件夹 \
  -o 输出目录 \
  -d 0 \
  -t 0.2
```

## 3. 参数说明

| 参数 | 是否必填 | 作用 |
| --- | --- | --- |
| `-c`, `--config` | 是 | 模型配置文件 |
| `-r`, `--resume` | 是 | 训练好的权重文件 |
| `-i-rgb`, `--input-rgb` | 是 | RGB 图片路径，或 RGB 图片文件夹 |
| `-i-npy`, `--input-npy` | 二选一 | 第二模态 `.npy/.npz` 文件，或文件夹 |
| `-i-png`, `--input-png` | 二选一 | 第二模态图片文件，或文件夹 |
| `-o`, `--output` | 否 | 输出目录，默认 `inference_results/exp` |
| `-d`, `--device` | 否 | 推理设备，`0` 表示 `cuda:0`，也可以写 `cpu` |
| `-t`, `--thrh` | 否 | 置信度阈值，默认 `0.2` |

输出目录会自动递增。例如 `inference_results/exp` 已存在时，可能输出到 `inference_results/exp2`。

## 4. 输入文件配对规则

### 单张图片

RGB 输入是单张图片时，第二模态可以直接给单个文件：

```text
RGB:      images/000001.jpg
Modality: modality/000001.npy
```

也可以给第二模态文件夹，脚本会按 RGB 图片的文件名自动查找：

```text
RGB:      images/000001.jpg
Modality: modality/
```

脚本会尝试查找：

```text
modality/000001.npy
modality/000001.npz
```

如果使用 `-i-png`，会查找常见图片后缀，例如：

```text
modality/000001.jpg
modality/000001.png
```

### 图片文件夹

RGB 输入是文件夹时，第二模态也必须是文件夹，并且文件名 stem 要一致：

```text
rgb/000001.jpg
rgb/000002.jpg

npy/000001.npy
npy/000002.npy
```

或者：

```text
images/01255.jpg
modality_images/01255.jpg
```

## 5. 目标检测示例

配置文件：

```bash
tools/tests/dfine-mm-ov.yml
```

权重：

```bash
outputs_tests/dfine_mm_ov/best_stg1.pth
```

单张图片推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-mm-ov.yml \
  -r outputs_tests/dfine_mm_ov/best_stg1.pth \
  -i-rgb /root/code/project/DEIM-MutilModel-Dataset/FLIR_v1_align/converted/rgb/val/FLIR_09223.jpg \
  -i-npy /root/code/project/DEIM-MutilModel-Dataset/FLIR_v1_align/converted/preview_npy/val \
  -o inference_results/mm_det \
  -d 0 \
  -t 0.2
```

文件夹推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-mm-ov.yml \
  -r outputs_tests/dfine_mm_ov/best_stg1.pth \
  -i-rgb /root/code/project/DEIM-MutilModel-Dataset/FLIR_v1_align/converted/rgb/val \
  -i-npy /root/code/project/DEIM-MutilModel-Dataset/FLIR_v1_align/converted/preview_npy/val \
  -o inference_results/mm_det \
  -d 0 \
  -t 0.2
```

## 6. 实例分割示例

配置文件：

```bash
tools/tests/dfine-seg-mm-ov.yml
```

权重：

```bash
outputs_tests/dfine_seg_mm_ov/best_stg1.pth
```

单张图片推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-seg-mm-ov.yml \
  -r outputs_tests/dfine_seg_mm_ov/best_stg1.pth \
  -i-rgb /root/code/project/dataset_seg/valid/2015-11-27_1649_jpg.rf.e209bae791aa06fe2c31536a62e1a523.jpg \
  -i-npy /root/code/project/dataset_seg/valid/npy/npz \
  -o inference_results/mm_seg \
  -d 0 \
  -t 0.2
```

文件夹推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-seg-mm-ov.yml \
  -r outputs_tests/dfine_seg_mm_ov/best_stg1.pth \
  -i-rgb /root/code/project/dataset_seg/valid \
  -i-npy /root/code/project/dataset_seg/valid/npy/npz \
  -o inference_results/mm_seg \
  -d 0 \
  -t 0.2
```

## 7. 旋转目标检测示例

配置文件：

```bash
tools/tests/dfine-obb-mm-ov.yml
```

权重：

```bash
outputs_tests/dfine_obb_mm_ov/best_stg2.pth
```

单张图片推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-obb-mm-ov.yml \
  -r outputs_tests/dfine_obb_mm_ov/best_stg2.pth \
  -i-rgb /root/code/project/dataset_dronevehicle_obb_mm/images/val/01255.jpg \
  -i-png /root/code/project/dataset_dronevehicle_obb_mm/modality_images/val \
  -o inference_results/mm_obb \
  -d 0 \
  -t 0.2
```

文件夹推理：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-obb-mm-ov.yml \
  -r outputs_tests/dfine_obb_mm_ov/best_stg2.pth \
  -i-rgb /root/code/project/dataset_dronevehicle_obb_mm/images/val \
  -i-png /root/code/project/dataset_dronevehicle_obb_mm/modality_images/val \
  -o inference_results/mm_obb \
  -d 0 \
  -t 0.2
```

## 8. 常见问题

### 找不到第二模态文件

报错示例：

```text
Missing modality file for xxx.jpg
```

检查第二模态文件名是否和 RGB 图片同名。例如：

```text
FLIR_09223.jpg
FLIR_09223.npy
```

### RGB 和第二模态尺寸不一致

报错示例：

```text
NPY/RGB size mismatch
Image modality/RGB size mismatch
```

说明 RGB 图片和第二模态原始尺寸不一致。需要先检查数据是否一一对齐。

### CUDA 不可用

如果机器没有可用 GPU，可以使用 CPU：

```bash
-d cpu
```

完整示例：

```bash
python tools/inference/mutilmodality/torch_inf.py \
  -c tools/tests/dfine-mm-ov.yml \
  -r outputs_tests/dfine_mm_ov/best_stg1.pth \
  -i-rgb /path/to/rgb.jpg \
  -i-npy /path/to/modality \
  -o inference_results/mm_cpu \
  -d cpu \
  -t 0.2
```

## 9. 输出结果

输出目录中每张图片的文件名和输入 RGB 图片一致：

```text
inference_results/mm_det/
└── FLIR_09223.jpg
```

可视化内容由任务类型决定：

- 目标检测：普通水平框。
- 实例分割：水平框和 mask。
- 旋转目标检测：旋转框四边形。
