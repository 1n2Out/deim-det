# featuremap.py 使用说明（请先看VideoBaiduYun.txt中的<featuremap脚本使用教程>视频）

脚本位置：

```bash
featuremap.py
```

这个脚本用于导出模型中间层的特征图。它会给每张输入图片生成一个文件夹，每个目标层再生成一个子文件夹，里面包含：

- 每个通道一张图片：`0.png`、`1.png`、`2.png` ...
- 所有通道求和后的图片：`sum.png`

## 1. 准备文件

运行前需要准备：

- 配置文件，例如 `tools/tests/dfine.yml`
- 训练权重，例如 `outputs_tests/dfine_notcache_pretrained/best_stg2.pth`
- 一张图片，或者一个图片文件夹

如果使用多模态配置，还需要准备第二模态文件或文件夹，例如 `.npy`、`.npz` 或配置支持的模态图片。

## 2. 修改参数

打开 `featuremap.py`，修改 `get_params()` 里的内容：

```python
def get_params():
    params = {
        'config': 'tools/tests/dfine.yml',
        'weight': 'outputs_tests/dfine_notcache_pretrained/best_stg2.pth',
        'device': 'cuda:0',
        'layer': ['backbone.stem', 'backbone.stages.0'],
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
| `layer` | 要导出特征图的层名，可以写多个 |
| `isUltralytics` | 普通 DEIM 配置一般填 `False` |
| `modality_path` | 多模态输入的第二模态路径，可选 |

## 3. 查看可用层名

默认主函数会执行：

```python
model.show_layer()
```

运行：

```bash
python featuremap.py
```

终端会打印模型层名，例如：

```text
Layer Name: backbone.stem, Layer Type: StemBlock
Layer Name: backbone.stages.0, Layer Type: Sequential
```

把想看的层名填到 `layer` 里即可。

## 4. 导出单张图片的特征图

在 `featuremap.py` 文件末尾，把调用代码改成：

```python
if __name__ == '__main__':
    model = deim_featuremap(**get_params())
    model.show_layer()
    model('demo.jpg', 'featuremap_result')
```

然后运行：

```bash
python featuremap.py
```

输出目录示例：

```text
featuremap_result/
└── demo/
    ├── backbone.stem/
    │   ├── 0.png
    │   ├── 1.png
    │   └── sum.png
    └── backbone.stages.0/
        ├── 0.png
        ├── 1.png
        └── sum.png
```

## 5. 导出一个文件夹的特征图

把输入图片路径换成图片文件夹：

```python
model('/path/to/images', 'featuremap_result')
```

脚本会处理文件夹中的：

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`

## 6. 多模态输入

如果配置是多模态模型，需要提供第二模态路径：

```python
params = {
    'config': 'tools/tests/dfine-mm-ov.yml',
    'weight': 'outputs_tests/dfine_mm_ov/best_stg1.pth',
    'device': 'cuda:0',
    'layer': ['backbone.stem'],
    'isUltralytics': False,
    'modality_path': '/path/to/modality',
}
```

也可以在调用时传入：

```python
model('/path/to/images', 'featuremap_result', modality_path='/path/to/modality')
```

如果输入是图片文件夹，`modality_path` 也应该是文件夹，并且第二模态文件名最好和 RGB 图片同名，例如：

```text
images/000001.jpg
modality/000001.npy
```

## 7. 注意事项

- 每次运行会删除并重新创建输出目录。
- 如果某个层输出不是 4 维特征图，脚本会跳过它。
- 如果不知道该填哪个层名，先运行一次 `python featuremap.py` 查看 `show_layer()` 输出。
- `sum.png` 通常最适合快速观察模型关注的大致区域。

