# heatmap.py 使用说明（请先看VideoBaiduYun.txt中的<heatmap脚本使用教程>视频）

脚本位置：

```bash
heatmap.py
```

这个脚本用于生成 Grad-CAM 热力图，帮助观察模型在图片中主要关注的位置。输出结果会把热力图叠加到原图上，也可以选择是否画检测框。

## 1. 安装依赖

脚本需要 `grad-cam==1.5.4`：

```bash
pip install grad-cam==1.5.4
```

如果环境里已经安装过，可以跳过这一步。

## 2. 准备文件

运行前需要准备：

- 配置文件，例如 `tools/tests/dfine.yml`
- 训练权重，例如 `outputs_tests/dfine_notcache_pretrained/best_stg2.pth`
- 一张图片，或者一个图片文件夹

如果使用多模态配置，还需要准备第二模态文件或文件夹。

## 3. 修改参数

打开 `heatmap.py`，修改 `get_params()`：

```python
def get_params():
    params = {
        'config': 'tools/tests/dfine.yml',
        'weight': 'outputs_tests/dfine_notcache_pretrained/best_stg2.pth',
        'device': 'cuda:0',
        'method': 'GradCAM',
        'layer': ['backbone.stem.stem1.conv'],
        'backward_type': 'all',
        'conf_threshold': 0.2,
        'ratio': 1.0,
        'show_box': True,
        'renormalize': False,
        'isUltralytics': False,
    }
    return params
```

常用参数说明：

| 参数 | 作用 |
| --- | --- |
| `config` | 模型配置文件路径 |
| `weight` | 模型权重路径 |
| `device` | 推理设备，例如 `cuda:0` 或 `cpu` |
| `method` | 热力图方法，例如 `GradCAM`、`GradCAMPlusPlus`、`XGradCAM`、`EigenCAM` |
| `layer` | 生成热力图使用的目标层，可以写多个 |
| `backward_type` | 反传目标，`class`、`box` 或 `all` |
| `conf_threshold` | 置信度阈值 |
| `ratio` | 使用前多少比例的预测结果参与反传 |
| `show_box` | 是否在热力图上画检测框 |
| `renormalize` | 是否把热力图限制在检测框内 |
| `isUltralytics` | 普通 DEIM 配置一般填 `False` |
| `modality_path` | 多模态输入的第二模态路径，可选 |
| `cam_input_key` | 多模态 Grad-CAM 使用的输入分支，默认 `rgb` |

## 4. 查看可用层名

默认主函数会执行：

```python
model.show_layer()
```

运行：

```bash
python heatmap.py
```

终端会打印模型层名。选择一个卷积层或特征层，填到 `layer` 里，例如：

```python
'layer': ['backbone.stem.stem1.conv']
```

## 5. 生成单张图片热力图

在 `heatmap.py` 文件末尾，把调用代码改成：

```python
if __name__ == '__main__':
    model = deim_heatmap(**get_params())
    model.show_layer()
    model('demo.jpg', 'heatmap_result')
```

然后运行：

```bash
python heatmap.py
```

输出文件：

```text
heatmap_result/result.png
```

## 6. 生成一个文件夹的热力图

把输入图片路径换成图片文件夹：

```python
model('/path/to/images', 'heatmap_result')
```

脚本会处理文件夹中的：

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`

输出文件名会和原图片文件名一致：

```text
heatmap_result/000001.jpg
heatmap_result/000002.jpg
```

## 7. 多模态输入

多模态模型需要提供第二模态路径：

```python
params = {
    'config': 'tools/tests/dfine-mm-ov.yml',
    'weight': 'outputs_tests/dfine_mm_ov/best_stg1.pth',
    'device': 'cuda:0',
    'method': 'GradCAM',
    'layer': ['backbone.stem.stem1.conv'],
    'backward_type': 'all',
    'conf_threshold': 0.2,
    'ratio': 1.0,
    'show_box': True,
    'renormalize': False,
    'isUltralytics': False,
    'modality_path': '/path/to/modality',
    'cam_input_key': 'rgb',
}
```

如果输入是图片文件夹，`modality_path` 也应该是文件夹，并且第二模态文件名最好和 RGB 图片同名：

```text
images/000001.jpg
modality/000001.npy
```

`cam_input_key` 默认是 `rgb`，表示热力图解释 RGB 分支。如果想看第二模态分支，可以按模型输入键改成对应名称。

## 8. 常用设置建议

只看热力图，不画检测框：

```python
'show_box': False
```

把热力图限制在检测框内：

```python
'renormalize': True
```

只根据分类分数反传：

```python
'backward_type': 'class'
```

换用 GradCAM++：

```python
'method': 'GradCAMPlusPlus'
```

## 9. 注意事项

- 每次运行会删除并重新创建输出目录。
- `layer` 建议选择卷积层或特征提取层，太靠后的层不一定适合生成清晰热力图。
- 如果报找不到层名，先运行 `python heatmap.py`，从 `show_layer()` 输出中复制层名。
- 如果显存不足，可以把 `device` 改成 `cpu`，或者只处理单张图片。

