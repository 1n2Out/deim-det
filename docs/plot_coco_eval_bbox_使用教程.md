# plot_coco_eval_bbox 使用教程

脚本位置：

```bash
tools/visualization/plot_coco_eval_bbox.py
```

这个脚本用来读取训练日志 `log.txt`，把里面的 COCO 检测指标画成曲线图。

最常用的是画：

- `AP`
- `AP50`

它适合用来看模型训练过程中精度有没有上升，也适合对比多个实验的效果。

---

## 1. 这个脚本需要什么文件

需要一个训练生成的 `log.txt` 文件。

一般训练完成后，日志会在实验输出目录下面，例如：

```text
outputs/xxx_exp/log.txt
```

`log.txt` 里面每一行通常是一条 JSON 记录。脚本会自动寻找这一项：

```text
test_coco_eval_bbox
```

如果日志里没有 `test_coco_eval_bbox`，脚本就没法画图。

---

## 2. 最简单的运行方式

在项目根目录运行：

```bash
python tools/visualization/plot_coco_eval_bbox.py outputs/你的实验目录/log.txt
```

例如：

```bash
python tools/visualization/plot_coco_eval_bbox.py outputs/dfine_hgnetv2_n_exp/log.txt
```

默认会生成图片：

```text
outputs_tests/coco_eval_bbox_trend.png
```

---

## 3. 也可以直接传实验目录

如果你的日志路径是：

```text
outputs/dfine_hgnetv2_n_exp/log.txt
```

除了传完整的 `log.txt`，也可以直接传目录：

```bash
python tools/visualization/plot_coco_eval_bbox.py outputs/dfine_hgnetv2_n_exp
```

脚本会自动去这个目录下面找：

```text
log.txt
```

---

## 4. 指定输出图片位置

使用 `-o` 或 `--output` 可以指定图片保存到哪里：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/dfine_hgnetv2_n_exp/log.txt \
  -o outputs/dfine_hgnetv2_n_exp/coco_eval_bbox.png
```

运行成功后，终端会看到类似输出：

```text
Saved plot to outputs/dfine_hgnetv2_n_exp/coco_eval_bbox.png
```

---

## 5. 对比多个实验

如果想把多个实验画到同一张图里，直接把多个 `log.txt` 写在命令后面：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/baseline_exp/log.txt \
  outputs/my_method_exp/log.txt \
  -o outputs/compare_coco_eval_bbox.png
```

这样图里会同时出现两个实验的曲线，方便对比谁的 AP 更高、收敛更快。

---

## 6. 给曲线改名字

默认情况下，脚本会用实验目录名作为曲线名称。

如果想自己指定名字，可以用 `--labels`：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/baseline_exp/log.txt \
  outputs/my_method_exp/log.txt \
  --labels baseline my_method \
  -o outputs/compare_coco_eval_bbox.png
```

注意：

- 有几个日志，就要写几个名字。
- 上面有 2 个 `log.txt`，所以 `--labels` 后面也要写 2 个名字。

---

## 7. 只画 AP 或只画 AP50

默认会同时画 `AP` 和 `AP50`。

如果只想画 `AP`：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/dfine_hgnetv2_n_exp/log.txt \
  --metrics ap \
  -o outputs/ap_curve.png
```

如果只想画 `AP50`：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/dfine_hgnetv2_n_exp/log.txt \
  --metrics ap50 \
  -o outputs/ap50_curve.png
```

如果想两个都画：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/dfine_hgnetv2_n_exp/log.txt \
  --metrics ap ap50 \
  -o outputs/ap_ap50_curve.png
```

---

## 8. 给图加标题

使用 `--title` 可以给整张图加标题：

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/dfine_hgnetv2_n_exp/log.txt \
  --title "COCO Eval BBox Trend" \
  -o outputs/coco_eval_bbox_trend.png
```

---

## 9. 常用参数

| 参数 | 作用 |
| --- | --- |
| `logs` | 要读取的日志文件或实验目录，可以写一个，也可以写多个 |
| `-o` / `--output` | 输出图片路径 |
| `--labels` | 自定义曲线名称，有几个日志就写几个名称 |
| `--metrics` | 选择要画的指标，可选 `ap`、`ap50` |
| `--title` | 设置图标题 |

---

## 10. 新手推荐命令

### 10.1 画单个实验

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/你的实验目录/log.txt \
  -o outputs/你的实验目录/coco_eval_bbox.png
```

### 10.2 对比两个实验

```bash
python tools/visualization/plot_coco_eval_bbox.py \
  outputs/baseline_exp/log.txt \
  outputs/new_method_exp/log.txt \
  --labels baseline new_method \
  -o outputs/compare_coco_eval_bbox.png
```

---

## 11. 常见问题

### 11.1 报错：`Log file not found`

意思是日志文件不存在。

检查路径是否写错，例如：

```bash
ls outputs/你的实验目录/log.txt
```

如果这个命令也找不到文件，说明路径不对，或者这个实验目录里没有 `log.txt`。

### 11.2 报错：`No test_coco_eval_bbox records found`

意思是日志里没有找到 `test_coco_eval_bbox`。

常见原因：

- 训练还没有跑到验证阶段。
- 这个 `log.txt` 不是检测任务的日志。
- 日志内容不完整。

### 11.3 报错：`--labels count must match the number of logs`

意思是 `--labels` 的数量和日志数量不一致。

例如你写了 2 个日志：

```bash
outputs/a/log.txt outputs/b/log.txt
```

那 `--labels` 后面也必须写 2 个名字：

```bash
--labels a b
```

### 11.4 图片目录不存在怎么办

不用手动创建。

例如你指定：

```bash
-o outputs/figures/coco_eval_bbox.png
```

如果 `outputs/figures` 不存在，脚本会自动创建。

---

## 12. 看图时主要看什么

新手可以先看这几点：

1. `AP` 有没有随着 epoch 逐渐上升。
2. `AP50` 有没有随着 epoch 逐渐上升。
3. 多个实验对比时，哪条曲线更高。
4. 曲线是不是很早就不再上升，如果是，可能说明训练已经基本收敛。

简单理解：

- 曲线越高，指标越好。
- 曲线上升越快，说明前期收敛越快。
- 曲线后面变平，说明模型提升变慢。
