# RadarMap 雷达图绘制说明

脚本位置：

```bash
tools/visualization/radarmap.py
```

这个脚本用于根据内置数据绘制模型指标雷达图。运行后会同时输出：

- `PDF` 文件
- `PNG` 文件

## 1. 修改数据

数据直接写在 `tools/visualization/radarmap.py` 顶部的 `DEFAULT_DATA` 里。

格式如下：

```python
DEFAULT_DATA = {
    "names": ["AP", "AP50", "AP75", "APs", "APm", "APl", "APtiny"],
    "model-a": [0.531, 0.847, 0.748, 0.601, 0.548, 0.721, 0.278],
    "model-b": [0.560, 0.870, 0.780, 0.670, 0.578, 0.760, 0.312],
}
```

说明：

- `names` 是雷达图上的指标名称。
- 每个模型一行，键名是模型名称，列表是该模型对应的指标数值。
- 每个模型的数值个数必须和 `names` 的指标个数一致。

## 2. 基本运行

在项目根目录运行：

```bash
python tools/visualization/radarmap.py
```

默认输出：

```text
radar_chart.pdf
radar_chart.png
```

## 3. 指定输出文件名

```bash
python tools/visualization/radarmap.py --output outputs/my_radar
```

会生成：

```text
outputs/my_radar.pdf
outputs/my_radar.png
```

## 4. 修改标题

```bash
python tools/visualization/radarmap.py --title "Model Performance Comparison"
```

## 5. 常用参数

| 参数 | 作用 |
| --- | --- |
| `--output` | 设置输出文件前缀，脚本会自动生成 `.pdf` 和 `.png` |
| `--title` | 设置图标题 |
| `--show` | 绘图后弹出显示窗口 |
| `--no-annotate` | 不显示每个点的数值 |
| `--no-highlight-best` | 不高亮每个指标的最佳值 |
| `--global-scale` | 所有指标共用同一个径向坐标范围 |
| `--metric-step` | 每个指标独立刻度时的步长，默认 `0.1` |
| `--ylim-min` | 全局坐标最小值，配合 `--global-scale` 使用 |
| `--ylim-max` | 全局坐标最大值，配合 `--global-scale` 使用 |

## 6. 示例命令

生成一张不显示普通点数值、只高亮最佳值的图：

```bash
python tools/visualization/radarmap.py --output radar_clean --no-annotate
```

使用全局坐标范围：

```bash
python tools/visualization/radarmap.py --global-scale --ylim-min 0.0 --ylim-max 1.0
```

只生成文件、不弹窗：

```bash
python tools/visualization/radarmap.py
```

弹窗查看：

```bash
python tools/visualization/radarmap.py --show
```

## 7. 注意事项

- 如果报“数值数量不一致”，检查每个模型列表长度是否和 `names` 一样。
- 如果模型太多，图例会自动移动到图下方。
- 默认使用每个指标独立刻度，更适合不同指标数值范围接近但不完全相同的情况。
