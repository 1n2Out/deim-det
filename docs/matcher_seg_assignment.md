# Matcher 添加 Seg/Mask 分配策略说明

本文说明如何在 `HungarianMatcher` 中加入实例分割的 mask 匹配代价，让分割任务的正样本分配不仅参考类别和框，也参考预测 mask 与 GT mask 的相似度。

## 1. 原来的匹配方式

原检测任务中，matcher 主要使用三类代价：

```text
C = cost_class * 分类代价
  + cost_bbox  * bbox L1 代价
  + cost_giou  * GIoU 代价
```

这适合目标检测，但实例分割中可能出现框很接近、mask 质量差异明显的情况。此时只看 box 可能会把 query 分给不合适的实例。

## 2. 新增的 mask 匹配代价

现在 matcher 在满足条件时会额外加入 mask 代价：

```text
C = 原检测匹配代价
  + cost_mask_ce   * mask BCE 代价
  + cost_mask_dice * mask Dice 代价
```

相关代码：

- `engine/deim/matcher.py`
  - `HungarianMatcher._has_mask_cost`
  - `HungarianMatcher._compute_mask_cost`
- `engine/deim/box_ops.py`
  - `batch_sigmoid_ce_loss`
  - `batch_dice_loss`

## 3. 什么时候会启用

mask 匹配是可选逻辑，不会默认影响检测任务。

只有同时满足下面条件才启用：

1. matcher 配置了 `mask_point_sample_ratio`
2. `outputs` 中存在 `pred_masks`
3. target 中存在 `masks`
4. `cost_mask_ce` 或 `cost_mask_dice` 至少一个不为 0

如果没有 mask，matcher 会自动回到原来的检测匹配逻辑。

## 4. 配置示例

以 `configs_easy/dfine-seg-mm-ov.yml` 为例：

```yaml
DEIMCriterion:
  matcher:
    type: HungarianMatcher
    weight_dict:
      cost_class: 2
      cost_bbox: 5
      cost_giou: 2
      cost_mask_ce: 5
      cost_mask_dice: 5
    alpha: 0.25
    gamma: 2.0
    mask_point_sample_ratio: 16
```

字段含义：

- `cost_mask_ce`: mask BCE 匹配代价权重
- `cost_mask_dice`: mask Dice 匹配代价权重
- `mask_point_sample_ratio`: mask 匹配时的点采样比例，数值越大，采样点越少，计算更快

## 5. 为什么使用点采样

直接用完整 mask 计算所有 query 和所有 GT 的 pairwise cost 会比较重。

当前实现会在归一化坐标上随机采样一批点：

```text
pred_masks -> point_sample -> pred mask logits
gt masks   -> point_sample -> gt mask labels
```

然后在采样点上计算：

- pairwise BCE cost
- pairwise Dice cost

这样可以降低显存和计算开销。

## 6. 对 change_matcher 的影响

如果启用了 `change_matcher`，原来的后期匹配代价是：

```text
C = - class_score * bbox_iou ^ iou_order_alpha
```

现在在有 mask 时会变成：

```text
C = - class_score * bbox_iou ^ iou_order_alpha
  + cost_mask_ce   * mask BCE 代价
  + cost_mask_dice * mask Dice 代价
```

因此后期匹配仍然保留 DEIM 的 IoU-order 策略，同时让 mask 质量参与分配。
