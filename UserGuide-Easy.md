# UserGuide-Easy版本

## 1. 简介

这个UserGuide是针对仅仅想快速上手做实验，发论文的同学而定制。  
教程视频：VideoBaiduYun.txt 中 UserGuide-Easy.md版本使用教程

## 1.1 基础模型推荐

1. 基础模型一定要选择DFine，不要选择DEIM，因为DEIM的训练策略会加大训练时间和显存要求，但是出来的效果大概率没有DFine好。对于模型尺寸的话，只推荐N或者S。
2. 参数配置文件部分只需要用configs_easy、configs/mutilmodality/yaml、configs/ultralytics-yaml。
3. 如果完全不使用主干权重的情况下，那么可以考虑把no_weight_vfl_epoch设置为百分之20的epoch，这样可以在前期加速收敛，并且会比不设置的精度高一些。
4. 如果你使用主干的预训练权重，建议把主干的学习率改为整体的一半，这样一般效果会更好。
5. VideoBaiduYun.txt中的Ultralytics配置文件版本教程还是建议按需看看。

## 1.2 环境安装

参考UserGuide.md中的**环境安装**

## 1.3 常用命令说明

参考UserGuide.md中的**相关命令说明**

## 1.4 项目内yml的额外说明

参考UserGuide.md中的**项目内yml一些额外参数说明**

## 1.5 训练建议

参考UserGuide.md中的**训练策略建议方案**

## 1.6 常见问题及解决方案

参考UserGuide.md中的**常见问题及解决方案**

## 1.7 Ultralytics-Yaml配置文件说明

1. configs/ultralytics-yaml/cfg 为目标检测的模型配置文件
2. configs/ultralytics-yaml/cfg-improve 为改进的模型配置文件
3. configs/ultralytics-yaml/seg-cfg 为实例分割的模型配置文件
4. configs/ultralytics-yaml/obb-cfg 为旋转目标检测的模型配置文件
5. configs/ultralytics-yaml/ov-cfg 为图文多模态目标检测的模型配置文件
6. configs/ultralytics-yaml/ov-seg-cfg 为图文多模态实例分割的模型配置文件
7. configs/ultralytics-yaml/ov-obb-cfg 为图文多模态旋转目标检测的模型配置文件
8. configs/mutilmodality/yaml 为图图多模态、图图文多模态的模型配置文件

### 1.7.1 特殊改进配置文件说明

1. configs/ultralytics-yaml/cfg-improve/transformer

  这部分请看 VideoBaiduYun.txt 中 Ultralytics配置文件版本教程 第12节

2. configs/ultralytics-yaml/cfg-improve/csp-block

  这部分请看 VideoBaiduYun.txt 中 Ultralytics配置文件版本教程 第6,7,18节

3. configs/ultralytics-yaml/cfg-improve/backbone

  这部分请看 VideoBaiduYun.txt 中 Ultralytics配置文件版本教程 第19节

## 1.8 训练epoch的修改说明

修改训练轮数时，不建议只改`epoches`一个参数。`configs_easy/dfine.yml`和`configs_easy/deim.yml`里还有一些参数会按照epoch控制数据增强、mixup、学习率阶段和EMA刷新，如果这些参数没有同步修改，可能会出现增强策略没有关闭、最后稳定训练阶段缺失、学习率阶段不合理等问题。

### 1.8.1 最需要注意的几个参数

| 参数 | 作用 | 是否需要跟着总epoch修改 |
| :--- | :--- | :--- |
| `epoches` | 总训练轮数 | 必须修改 |
| `stop_epoch` | 停止多尺度、强增强，并触发EMA刷新 | 通常需要修改 |
| `policy.epoch` | 控制图片级数据增强在哪些epoch启用或关闭 | 通常需要修改 |
| `mixup_epochs` | 控制MixUp在哪个区间启用 | 只在`deim.yml`里需要注意 |
| `flat_epoch` | flatcosine学习率中保持初始学习率的结束位置 | `deim.yml`里建议同步修改 |
| `no_aug_epoch` | 最后多少个epoch进入低学习率稳定阶段 | 一般保持原值即可 |
| `checkpoint_freq` | 每多少个epoch保存一次权重 | 短训时建议适当改小 |

### 1.8.2 修改`configs_easy/dfine.yml`

`dfine.yml`的默认配置是：

```yaml
epoches: 132

train_dataloader:
  dataset:
    transforms:
      policy:
        epoch: 120
  collate_fn:
    stop_epoch: 120

no_aug_epoch: 0
checkpoint_freq: 12
```

这里可以理解为：总共训练132个epoch，在第120个epoch之后关闭一部分强数据增强，并刷新EMA，最后大约12个epoch用于更稳定地收敛。

推荐修改规则：

```text
stop_epoch = epoches - 12
policy.epoch = stop_epoch
collate_fn.stop_epoch = stop_epoch
```

例如想把DFine训练改成100个epoch，可以这样改：

```yaml
epoches: 100

train_dataloader:
  dataset:
    transforms:
      policy:
        epoch: 88
  collate_fn:
    stop_epoch: 88

checkpoint_freq: 10
```

注意：如果只把`epoches`改成100，但`policy.epoch`和`stop_epoch`还保持120，那么训练在第100个epoch就结束了，原本第120个epoch才会触发的增强关闭和EMA刷新都不会发生。

### 1.8.3 修改`configs_easy/deim.yml`

`deim.yml`的训练策略比`dfine.yml`复杂一些，因为它额外使用了Mosaic和MixUp。默认配置是：

```yaml
epoches: 132

train_dataloader:
  dataset:
    transforms:
      policy:
        epoch: [4, 64, 120]
  collate_fn:
    mixup_epochs: [4, 64]
    stop_epoch: 120

flat_epoch: 64
no_aug_epoch: 12
checkpoint_freq: 12
```

这几个数字可以这样理解：

| 阶段 | epoch范围 | 主要行为 |
| :--- | :--- | :--- |
| 前期稳定阶段 | `0 ~ 4` | 不使用Mosaic、MixUp等强增强 |
| 中期强增强阶段 | `4 ~ 64` | 使用Mosaic和MixUp |
| 常规增强阶段 | `64 ~ 120` | 关闭Mosaic和MixUp，但仍保留部分普通增强 |
| 最后稳定阶段 | `120 ~ 132` | 关闭主要强增强，进入最后收敛 |

推荐修改规则：

```text
no_aug_epoch 一般保持 12
stop_epoch = epoches - no_aug_epoch
flat_epoch = 4 + stop_epoch // 2
policy.epoch = [4, flat_epoch, stop_epoch]
mixup_epochs = [4, flat_epoch]
```

例如想把DEIM训练改成100个epoch，可以这样改：

```yaml
epoches: 100

train_dataloader:
  dataset:
    transforms:
      policy:
        epoch: [4, 48, 88]
  collate_fn:
    mixup_epochs: [4, 48]
    stop_epoch: 88

flat_epoch: 48
no_aug_epoch: 12
checkpoint_freq: 10
```

计算过程是：

```text
stop_epoch = 100 - 12 = 88
flat_epoch = 4 + 88 // 2 = 48
```

## 1.9 训练尺寸的修改说明

`configs_easy`里的默认训练尺寸是640。如果只是想把输入尺寸从640改成其他尺寸，不要只改一个地方，建议把下面几个位置一起改掉。

### 1.9.1 最需要修改的几个参数

| 参数 | 作用 | 修改建议 |
| :--- | :--- | :--- |
| `eval_spatial_size` | 验证、推理和模型内部使用的输入尺寸 | 必须修改 |
| 训练集里的`Resize, size` | 训练图片最终缩放到的尺寸 | 必须修改 |
| 验证集里的`Resize, size` | 验证图片最终缩放到的尺寸 | 必须修改 |
| `collate_fn.base_size` | batch拼接和多尺度训练的基础尺寸 | 必须修改 |
| `Mosaic.output_size` | Mosaic增强输出尺寸 | 只在DEIM相关配置里需要改 |
| `cache_imgsz` | 开启`ram_cache`时缓存图片的尺寸 | 一般可不改，开启`ram_cache: true`时建议同步修改 |

一般建议训练尺寸使用32的倍数，例如`416`、`512`、`640`、`800`、`960`、`1024`。尺寸越大，小目标可能更容易学到，但显存占用和训练时间也会明显增加；如果改大后显存不够，优先把`total_batch_size`调小。

### 1.9.2 修改DFine相关配置

以把训练尺寸从640改成960为例，`configs_easy/dfine.yml`、`dfine-seg.yml`、`dfine-mm.yml`、`dfine-ov.yml`这类DFine配置主要改下面几处：

```yaml
eval_spatial_size: [960, 960]

train_dataloader:
  dataset:
    transforms:
      ops:
      - {type: Resize, size: [960, 960]}
  collate_fn:
    base_size: 960

val_dataloader:
  dataset:
    transforms:
      ops:
      - {type: Resize, size: [960, 960]}
```

简单理解：`eval_spatial_size`、训练`Resize`、验证`Resize`、`base_size`这四个地方保持一致即可。

### 1.9.3 修改DEIM相关配置

`configs_easy/deim.yml`、`deim-seg.yml`、`deim-mm.yml`、`deim-ov.yml`这类DEIM配置比DFine多一个Mosaic。Mosaic的`output_size`一般设置为训练尺寸的一半。

例如把训练尺寸从640改成960，可以这样改：

```yaml
eval_spatial_size: [960, 960]

train_dataloader:
  dataset:
    transforms:
      ops:
      - {type: Mosaic, output_size: 480, rotation_range: 10, translation_range: [
          0.1, 0.1], scaling_range: [0.5, 1.5], probability: 1.0, fill_value: 0, use_cache: false,
        max_cached_images: 50, random_pop: true}
      - {type: Resize, size: [960, 960]}
  collate_fn:
    base_size: 960

val_dataloader:
  dataset:
    transforms:
      ops:
      - {type: Resize, size: [960, 960]}
```

如果是多模态DEIM配置，Mosaic名字可能是`MultimodalMosaic`，修改方法一样，也是把`output_size`改成训练尺寸的一半。

### 1.9.4 最简单的检查方式

修改完之后，在你改的yml里搜索原来的尺寸，例如默认是640，就搜索`640`。如果还看到这些位置没有改，一般就需要继续同步：

```text
eval_spatial_size: [640, 640]
Resize, size: [640, 640]
base_size: 640
output_size: 320
```

如果只是从640改成960，那么对应关系就是：

```text
640 -> 960
320 -> 480
```

## 1.10 整合多个创新点的说明视频

1. [YOLOV8-不会把多个改进整合到一个yaml配置文件里面？那来看看这个吧！从简到难手把手带你整合三个yaml](https://www.bilibili.com/video/BV15H4y1Y7a2/)
2. [细谈目标检测中的小目标检测头和大目标检测检测头，并教懂你怎么加微小目标、极大目标检测头！](https://www.bilibili.com/video/BV1jkDWYFEwx/)
3. [不会看YOLO的模型yaml配置文件？那你还怎么整合多个配置文件！](https://www.bilibili.com/video/BV1oiBRYnEEw/)
4. [不会把多个创新点整合到一个yaml配置文件里面？那来看看这个吧！手把手来你整合创新点！](https://www.bilibili.com/video/BV1DUBRYGE3b/)

## 更新日志在UpdateLog.md

## 模块列表在ModuleList.md

## 模型训练显存参考

| 模型  | 数据集 | BatchSize | 最大占用显存 | 操作系统 |
| :-------: | :-------: | :-------: | :-------: | :-------: |
| DFine-S | Visdrone2019 | 8 | 12G | Linux |
| DEIM-N | Visdrone2019 | 4 | 16G | Linux |
| DEIM-S | Visdrone2019 | 4 | 22G | Linux |

个人建议：强烈推荐用DFine系列的模型，DEIM不仅训练占显存，还训练得慢，效果还没有DFine好。
