# Semantic-Aware Closed-Vocab Detection

## 图文多模态的架构讲解:

## text-encoder 模型来源

1. https://github.com/apple/ml-mobileclip

    1. CVPR2024-MobileClip
    2. TMLR2025-MobileClip2

2. https://github.com/google-deepmind/tips

    1. ICLR2025-TIPS
    2. CVPR2026-TIPSv2

3. https://github.com/google-research/big_vision

    1. SigLIP2

4. https://github.com/facebookresearch/perception_models （PE-Core）
   
    1. NeurIPS2025-Perception Encoder

## 权重下载链接

链接：https://pan.baidu.com/s/1_9GpngCUFm_hCcWBrSZ-Lw?pwd=faac 提取码: faac

## 文本特征缓存是什么

Closed-Vocab 检测里，类别名称会先经过 text-encoder 编码成文本特征。训练或推理时模型直接读取这些文本特征，而不是每次都重新跑 text-encoder。

本项目的文本缓存是一个 `.pth` 文件，里面包含：

- `text_feats`: 每个类别对应的文本特征，shape 通常是 `[num_classes, text_dim]`
- `prompts`: 实际送入 text-encoder 的文本，例如 `a photo of a car`
- `categories`: COCO annotation 里的类别名，按 category id 从小到大排序
- `prompt_template`: 生成 prompt 时使用的模板

配置文件通过 `text_cache_file` 读取它，例如：

```yaml
text_cache_file: text_embedding/tips_v2_visdrone_text_cache.pth
```

生成缓存时，`--ann` 可以指向 COCO 格式的 annotation json，也可以指向 OBBDetection 使用的 `data.yaml`。

COCO JSON 里面至少要有 `categories` 字段：

```json
{
  "categories": [
    {"id": 1, "name": "pedestrian"},
    {"id": 2, "name": "car"}
  ]
}
```

OBB `data.yaml` 里面至少要有 `names` 字段，支持 dict 或 list：

```yaml
names:
  0: plane
  1: ship
```

## 生成 MobileCLIP 文本缓存

脚本路径：

```bash
tools/ov/build_mobileclip_text_cache.py
```

适用于 MobileCLIP TorchScript text-encoder，例如：

```bash
weight/text-encoder/mobileclip_blt.ts
```

### 推荐命令

以 VisDrone 为例：

```bash
python tools/ov/build_mobileclip_text_cache.py \
  --ann /root/dataset/dataset_visdrone/VisDrone2019-DET-val/annotations/val.json \
  --out text_embedding/mobileclip_visdrone_text_cache.pth \
  --model-path weight/text-encoder/mobileclip_blt.ts \
  --tokenizer-path weight/text-encoder/clip-vit-base-patch32 \
  --tokenizer-local-files-only \
  --prompt_template "a photo of a {}" \
  --device cuda
```

如果没有 GPU，可以把最后一行改成：

```bash
  --device cpu
```

### 参数说明

- `--ann`: COCO annotation JSON 或 OBB `data.yaml` 路径，用来读取类别名。
- `--out`: 输出的文本缓存 `.pth` 路径。
- `--model-path`: MobileCLIP 的 TorchScript text-encoder 权重路径。
- `--tokenizer-path`: CLIP tokenizer 路径。可以是 Hugging Face 模型名，也可以是本地目录。
- `--tokenizer-local-files-only`: 只从本地读取 tokenizer，不访问网络。
- `--prompt_template`: 类别 prompt 模板，默认是 `a photo of a {}`。
- `--device`: 编码设备，常用 `cuda` 或 `cpu`。

### 本地 tokenizer 准备

MobileCLIP 脚本使用 CLIP tokenizer。为了避免每次联网，建议提前保存到本地：

```bash
python -c 'from transformers import CLIPTokenizerFast; CLIPTokenizerFast.from_pretrained("openai/clip-vit-base-patch32").save_pretrained("weight/text-encoder/clip-vit-base-patch32")'
```

之后生成缓存时使用：

```bash
--tokenizer-path weight/text-encoder/clip-vit-base-patch32 \
--tokenizer-local-files-only
```

如果只是临时在线使用，也可以这样：

```bash
--tokenizer-path openai/clip-vit-base-patch32
```

这种方式第一次会从 Hugging Face 下载，后续通常会走本机缓存，但仍可能联网检查文件。

## 生成 TIPS 文本缓存

脚本路径：

```bash
tools/ov/build_tips_text_cache.py
```

适用于 TIPS TorchScript text-encoder，例如：

```bash
weight/text-encoder/tips_v2_oss_b14_text.ts
```

TIPS tokenizer 是 SentencePiece 模型，通常是：

```bash
weight/text-encoder/tokenizer.model
```

### 推荐命令

以 VisDrone 为例：

```bash
python tools/ov/build_tips_text_cache.py \
  --ann /root/dataset/dataset_visdrone/VisDrone2019-DET-val/annotations/val.json \
  --out text_embedding/tips_v2_visdrone_text_cache.pth \
  --model-path weight/text-encoder/tips_v2_oss_b14_text.ts \
  --tokenizer-path weight/text-encoder/tokenizer.model \
  --prompt_template "a photo of a {}" \
  --device cuda
```

如果没有 GPU：

```bash
  --device cpu
```

### 参数说明

- `--ann`: COCO annotation JSON 或 OBB `data.yaml` 路径，用来读取类别名。
- `--out`: 输出的文本缓存 `.pth` 路径。
- `--model-path`: TIPS 的 TorchScript text-encoder 权重路径。
- `--tokenizer-path`: TIPS 的 SentencePiece tokenizer 文件路径，通常是 `tokenizer.model`。
- `--prompt_template`: 类别 prompt 模板，默认是 `a photo of a {}`。
- `--device`: 编码设备，常用 `cuda` 或 `cpu`。

TIPS 脚本会把 prompt 转成小写，并把输出文本特征做 L2 normalize。生成后的 `.pth` 可以直接填到配置文件的 `text_cache_file`。

## 生成 SigLIP2 文本缓存

脚本路径：

```bash
tools/ov/build_siglip2_text_cache.py
```

适用于已经导出的 SigLIP2 TorchScript text-encoder。`--model-path` 和 `--tokenizer-path` 必须是本地路径，路径不存在会直接报错，不会回退到 Hugging Face 下载。

SigLIP2 的 `.ts` 必须在 CUDA 上导出，也只能在 CUDA 上运行。`--device` 必须是 `cuda`，不要用 `cpu`。CPU trace 会把 attention mask 冻在 CPU 上，GPU 推理会报 `attn_bias is on cpu`。

### 推荐命令

以 VisDrone 为例：

```bash
python tools/ov/build_siglip2_text_cache.py \
  --ann /root/dataset/dataset_visdrone/VisDrone2019-DET-val/annotations/val.json \
  --out text_embedding/siglip2_visdrone_text_cache.pth \
  --model-path weight/text-encoder/siglip2_base_text.ts \
  --tokenizer-path weight/text-encoder/siglip2-base-patch16-224 \
  --prompt_template "a photo of a {}" \
  --device cuda
```

### 参数说明

- `--ann`: COCO annotation JSON 或 OBB `data.yaml` 路径，用来读取类别名。
- `--out`: 输出的文本缓存 `.pth` 路径。
- `--model-path`: 本地 SigLIP2 TorchScript text-encoder 路径，必须存在。
- `--tokenizer-path`: 本地 SigLIP2 tokenizer 目录，必须存在。
- `--prompt_template`: 类别 prompt 模板，默认是 `a photo of a {}`。
- `--device`: 必须是 `cuda`。SigLIP2 TorchScript 只能在 CUDA 上运行。

SigLIP2 脚本会把输出文本特征做 L2 normalize。Base 模型的 `text_dim` 是 768，和当前 TIPS B14 配置兼容，通常只需要改 `text_cache_file`。

## 生成 PE-Core 文本缓存

脚本路径：

```bash
tools/ov/build_pe_text_cache.py
```

适用于已经导出的 PE-Core TorchScript text-encoder。同样只接受本地 `--model-path` 和 `--tokenizer-path`。

### 推荐命令

以 VisDrone 为例：

```bash
python tools/ov/build_pe_text_cache.py \
  --ann /root/dataset/dataset_visdrone/VisDrone2019-DET-val/annotations/val.json \
  --out text_embedding/pe_core_b_visdrone_text_cache.pth \
  --model-path weight/text-encoder/pe_core_b16_text.ts \
  --tokenizer-path weight/text-encoder/pe-core-b16-tokenizer \
  --prompt_template "a photo of a {}" \
  --device cuda
```

如果没有 GPU：

```bash
  --device cpu
```

### 参数说明

- `--ann`: COCO annotation JSON 或 OBB `data.yaml` 路径，用来读取类别名。
- `--out`: 输出的文本缓存 `.pth` 路径。
- `--model-path`: 本地 PE-Core TorchScript text-encoder 路径，必须存在。
- `--tokenizer-path`: 本地 PE-Core tokenizer 目录，必须存在。
- `--prompt_template`: 类别 prompt 模板，默认是 `a photo of a {}`。
- `--device`: 编码设备，常用 `cuda` 或 `cpu`。

PE-Core 脚本会把输出文本特征做 L2 normalize。B 模型的 `text_dim` 是 1024，使用时必须同时改配置里的 `text_dim: 1024`。

## 常见数据集示例

VisDrone：

```bash
python tools/ov/build_tips_text_cache.py \
  --ann /root/dataset/dataset_visdrone/VisDrone2019-DET-val/annotations/val.json \
  --out text_embedding/tips_v2_visdrone_text_cache.pth \
  --model-path weight/text-encoder/tips_v2_oss_b14_text.ts \
  --tokenizer-path weight/text-encoder/tokenizer.model \
  --device cuda
```

M3FD：

```bash
python tools/ov/build_tips_text_cache.py \
  --ann /root/code/project/DEIM-MutilModel-Dataset/M3FD/annotations/instances_test.json \
  --out text_embedding/tips_v2_m3fd_text_cache.pth \
  --model-path weight/text-encoder/tips_v2_oss_b14_text.ts \
  --tokenizer-path weight/text-encoder/tokenizer.model \
  --device cuda
```

FLIR：

```bash
python tools/ov/build_tips_text_cache.py \
  --ann /root/code/project/DEIM-MutilModel-Dataset/FLIR_v1_align/converted/annotations/instances_val_rgb.json \
  --out text_embedding/tips_v2_FLIR_text_cache.pth \
  --model-path weight/text-encoder/tips_v2_oss_b14_text.ts \
  --tokenizer-path weight/text-encoder/tokenizer.model \
  --device cuda
```

如果你的 annotation 路径不同，只需要替换 `--ann`。COCO 数据集可以复制正在使用的 dataset 配置里的 `val_dataloader.dataset.ann_file`；OBBDetection 数据集可以复制 `val_dataloader.dataset.data_yaml`。输出文件名如果不同，也要同步修改训练配置里的 `text_cache_file`。

## 生成后如何检查

生成成功后，脚本会打印：

```text
saved=text_embedding/xxx_text_cache.pth
shape=(类别数, 文本特征维度)
categories=类别1,类别2,...
```

也可以手动检查：

```bash
python - <<'PY'
import torch
cache = torch.load("text_embedding/tips_v2_visdrone_text_cache.pth", map_location="cpu")
print(cache.keys())
print(cache["text_feats"].shape)
print(cache["categories"])
print(cache["prompts"][:3])
PY
```

确认点：

- `text_feats.shape[0]` 要等于数据集类别数。
- `categories` 顺序要和 annotation 里的 category id 顺序一致；OBB `data.yaml` 会按 `names` 的类别 id 顺序生成。
- 配置文件中的 `num_classes` 要和缓存类别数一致。
- 配置文件中的 `text_cache_file` 要指向刚生成的 `.pth`。

## 如何选择 text-encoder

都可以生成 closed-vocab 文本缓存，但必须和模型配置里的文本维度、text adapter 设计匹配。仓库默认 OV yaml 仍指向 TIPS。

| encoder | 推荐 cache 脚本 | 示例 `text_cache_file` | `text_dim` |
|---|---|---|---|
| TIPS B14（默认） | `build_tips_text_cache.py` | `text_embedding/tips_v2_visdrone_text_cache.pth` | 768 |
| MobileCLIP | `build_mobileclip_text_cache.py` | `text_embedding/mobileclip_visdrone_text_cache.pth` | 512 |
| SigLIP2 Base | `build_siglip2_text_cache.py` | `text_embedding/siglip2_visdrone_text_cache.pth` | 768 |
| PE-Core B | `build_pe_text_cache.py` | `text_embedding/pe_core_b_visdrone_text_cache.pth` | 1024 |