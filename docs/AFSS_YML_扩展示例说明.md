# AFSS YML 扩展示例说明

此内容可以参考B站视频：https://www.bilibili.com/video/BV1wgQrBEEbC/
论文：https://arxiv.org/pdf/2603.17684

注意：如果你已经做了部分实验后，建议先用相同的基准模型配置文件加上AFSS策略进行训练，看看加上AFSS策略训练是否会掉点，如果确定能加速训练且不会影响精度，后续的实验都可以使用AFSS策略

这份文档优先回答两个问题：

- `tools/utils/generate_afss_yml.py` 是做什么的
- 怎么最快把一个普通训练配置扩展成 AFSS 配置

如果你只是想先跑起来，先看第 1 节；后面的章节再讲配置结构、示例和常见坑。

---

## 1. 先看怎么用

### 1.1 `tools/utils/generate_afss_yml.py` 的作用

这个脚本用来把一个已有训练配置 `xxx.yml` 自动扩展成一个可直接训练的 AFSS 配置 `xxx_afss.yml`。

它会自动完成下面这些事情：

1. 读取原始配置，并基于原配置解析后的有效内容生成新的 AFSS 配置
2. 把 `train_dataloader.dataset` 包成 `AFSSDataset`
3. 自动新增一个 `afss_update_dataloader`
4. 自动新增一个默认的 `AFSS:` 参数块
5. 自动设置输出路径为 `./outputs/afss_training/<配置名>_afss`
6. 如果原配置是分割任务，会自动把 `return_masks` 处理成 `True`
7. 如果目标文件已存在，会拒绝覆盖，避免把现有配置冲掉

可以把它理解成一个“AFSS 包装器生成器”。

---

### 1.2 命令格式

```bash
python tools/utils/generate_afss_yml.py --config <原始配置路径> [--output-dir <输出目录>]
```

参数说明：

- `--config` / `-c`：必填，原始训练 yml 路径
- `--output-dir`：选填，生成的 `*_afss.yml` 放到哪个目录，默认是 `configs/afss_training`

---

### 1.3 最常见的用法

#### 用法 1：直接生成到默认目录

```bash
python tools/utils/generate_afss_yml.py -c configs/dfine/dfine_hgnetv2_n_custom.yml
```

默认会生成：

```text
configs/afss_training/dfine_hgnetv2_n_custom_afss.yml
```

#### 用法 2：生成到你指定的目录

```bash
python tools/utils/generate_afss_yml.py \
  -c configs/deim/deim_hgnetv2_n_custom.yml \
  --output-dir configs/deim
```

会生成：

```text
configs/deim/deim_hgnetv2_n_custom_afss.yml
```

当前仓库里就有一个这样的现成示例：

- [configs/deim/deim_hgnetv2_n_custom_afss.yml](/root/code/project/DEIM/configs/deim/deim_hgnetv2_n_custom_afss.yml)

---

### 1.4 生成后建议立刻检查什么

脚本已经把 AFSS 的骨架补好了，但生成后仍然建议你快速检查以下几项：

1. `img_folder` 和 `ann_file` 是否是你现在要训练的数据路径
2. `output_dir` 是否符合你的实验目录习惯
3. `afss_update_dataloader` 的 batch size 是否合适
4. `AFSS` 里的阈值和 refresh 间隔是否符合你的实验预期
5. 目标文件是否已经存在

尤其最后一条要注意：脚本不会覆盖同名文件。  
如果你之前已经生成过同名 `*_afss.yml`，需要先改名、删除旧文件，或者换一个 `--output-dir`。

---

### 1.5 生成后怎么训练

生成完 `*_afss.yml` 后，训练方式和普通配置一样，只是把 `-c` 指到新文件：

```bash
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/deim/deim_hgnetv2_n_custom_afss.yml --seed=0
```

如果你平时用多卡，保持你原来的 `torch.distributed.run` 或 `torchrun` 命令格式即可，只需要把配置路径换成新的 AFSS yml。

---

## 2. 生成出来的 AFSS 配置，本质上多了什么

把普通训练配置扩展成 AFSS 配置，核心只需要补 3 块：

1. 把 `train_dataloader.dataset` 包成 `AFSSDataset`
2. 增加一个 `afss_update_dataloader`
3. 增加一个 `AFSS:` 参数块

可以把它理解成：

- 原来的 `train_dataloader` 负责真正训练
- 新加的 `afss_update_dataloader` 负责周期性 refresh 打分
- `AFSSDataset` 负责根据 refresh 结果切换 active subset

---

## 3. 最推荐的写法

最稳妥的写法是：

- `__include__` 继续继承原始配置
- 只在新文件里覆盖 AFSS 相关部分
- 不改原始基线配置

例如：

```yaml
__include__: [
  '../deim/deim_hgnetv2_n_custom.yml'
]
```

这样做的好处是：

- 原始配置不受影响
- AFSS 配置和非 AFSS 配置分开维护
- 回退很简单
- 原始训练配置里的大部分训练参数都能继续复用

---

## 4. 通用改法模板

下面是一个通用模板，适合检测任务：

```yaml
__include__: [
  '../path/to/original_config.yml'
]

output_dir: ./outputs/your_config_afss

train_dataloader:
  dataset:
    type: AFSSDataset
    dataset:
      type: CocoDetection
      img_folder: /your/train/images
      ann_file: /your/train/annotations.json
      return_masks: False
      transforms:
        type: Compose
        ops:
          - {type: Resize, size: [640, 640]}
          - {type: ConvertPILImage, dtype: 'float32', scale: True}
          - {type: ConvertBoxes, fmt: 'cxcywh', normalize: True}

afss_update_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /your/train/images
    ann_file: /your/train/annotations.json
    return_masks: False
    transforms:
      type: Compose
      ops:
        - {type: Resize, size: [640, 640]}
        - {type: ConvertPILImage, dtype: 'float32', scale: True}
  shuffle: False
  total_batch_size: 8
  num_workers: 4
  drop_last: False
  pin_memory: True
  collate_fn:
    type: BatchImageCollateFunction

AFSS:
  enabled: True
  dump_refresh_json: False
  easy_threshold: 0.85
  moderate_threshold: 0.55
  easy_ratio: 0.02
  moderate_ratio: 0.4
  easy_review_gap: 10
  moderate_gap: 3
  update_interval: 5
  warmup_epochs: 5
  review_force_cap_ratio: 0.5
  iou_threshold: 0.5
  conf_threshold: 0.25
  random_seed: 0
```

---

## 5. 这 3 块分别是什么意思

### 5.1 `AFSSDataset`

原来可能是：

```yaml
train_dataloader:
  dataset:
    type: CocoDetection
```

改成：

```yaml
train_dataloader:
  dataset:
    type: AFSSDataset
    dataset:
      type: CocoDetection
      ...
```

意思是：

- 训练集外面再包一层 `AFSSDataset`
- 里面真正的数据集还是原来的 `CocoDetection`

这样 AFSS 才能在每个 epoch 动态切换 active subset。

### 5.2 `afss_update_dataloader`

这个 dataloader 不是用来训练的，是用来 refresh 打分的。

建议：

- 用训练集数据
- `shuffle: False`
- 变换尽量轻量
- 一般只保留 `Resize + ConvertPILImage`

原因是：

- refresh 的目标是稳定评估当前样本难度
- 不需要 mixup、mosaic 这类强增强

### 5.3 `AFSS` 参数块

这里控制 AFSS 的启用和调度策略。

常用参数：

- `enabled`：是否开启
- `dump_refresh_json`：refresh 后是否输出 json
- `easy_threshold`：easy 阈值
- `moderate_threshold`：moderate 阈值
- `update_interval`：每隔多少 epoch refresh 一次
- `warmup_epochs`：前多少 epoch 不做 refresh

### 5.4 结合论文的参数调整建议

下面这组默认值：

```yaml
easy_threshold: 0.85
moderate_threshold: 0.55
easy_ratio: 0.02
moderate_ratio: 0.4
easy_review_gap: 10
moderate_gap: 3
update_interval: 5
warmup_epochs: 5
review_force_cap_ratio: 0.5
```

建议优先作为第一版实验起点。  
原因是：其中大部分值不是随意拍出来的，而是直接对应论文 `2603.17684v1.pdf` 第 3 节的方法定义，间隔类参数还在 Table 5 里做了消融验证。

先说一个总原则：

- `easy_threshold`、`moderate_threshold`、`easy_ratio`、`moderate_ratio`、`review_force_cap_ratio` 更接近“采样策略形状”
- `easy_review_gap`、`moderate_gap`、`update_interval`、`warmup_epochs` 更接近“调度节奏”

实际调参时，建议先固定阈值和比例，只微调“节奏参数”；只有当你确认样本分桶明显不合理时，再动阈值和比例。

#### 1. `easy_threshold: 0.85`

论文依据：

- 论文式 (2) 直接把 `min(P, R) > 0.85` 定义为 easy

调整建议：

- 默认建议保持 `0.85`
- 如果你的数据集较难、标注噪声较大、小目标很多，或者模型前期 precision/recall 波动很大，可以适当调高到 `0.88 ~ 0.90`
- 如果你更强调训练加速，并且已经确认 easy 样本确实很多，可以试着降到 `0.80 ~ 0.83`

如何理解：

- 调高 `easy_threshold`：会让进入 easy 桶的样本变少，策略更保守，通常更稳，但加速会变弱
- 调低 `easy_threshold`：会让更多样本提前进入 easy 桶，训练更激进，可能更快，但也更容易把“其实还没学稳”的样本过早降频

#### 2. `moderate_threshold: 0.55`

论文依据：

- 论文式 (2) 直接把 `0.55 <= min(P, R) <= 0.85` 定义为 moderate
- 因此 `min(P, R) < 0.55` 的样本会被视为 hard，并在每个 epoch 都参与训练

调整建议：

- 默认建议保持 `0.55`
- 如果你希望 hard 样本更多一些，训练策略更稳，可以升到 `0.60`
- 如果你希望 moderate 桶更大一些、减少 hard 桶占比，可以降到 `0.50`

如何理解：

- 调高 `moderate_threshold`：会把更多样本划进 hard，训练更保守，通常更稳但更慢
- 调低 `moderate_threshold`：会把一部分原本的 hard 样本放进 moderate，训练更省算力，但有可能降低对困难样本的持续学习强度

#### 3. `easy_ratio: 0.02`

论文依据：

- 论文式 (6) 明确规定 easy 样本每个 epoch 只采样 `2%`

调整建议：

- 默认建议保持 `0.02`
- 如果你的 easy 样本非常多，而且后期训练明显仍有冗余，可以尝试降到 `0.01`
- 如果你发现 easy 样本被降频后出现回退，或者类别间长尾分布明显，可以升到 `0.03 ~ 0.05`

如何理解：

- `easy_ratio` 太小：容易进一步提速，但可能让已学会样本回看不够
- `easy_ratio` 太大：会降低 AFSS 的主要提速收益

#### 4. `moderate_ratio: 0.4`

论文依据：

- 论文式 (9) 直接把 moderate 的随机补充预算定义为 `0.4 * |D2|`

调整建议：

- 默认建议保持 `0.4`
- 如果 moderate 桶很大，且你更关注加速，可以试到 `0.30 ~ 0.35`
- 如果你的 moderate 样本经常在 easy 和 hard 之间来回摆动，说明这部分样本还不稳定，可以升到 `0.45 ~ 0.50`

如何理解：

- 降低 `moderate_ratio`：更快，但 moderate 样本覆盖会变弱
- 提高 `moderate_ratio`：更稳，但训练时间会上升

#### 5. `easy_review_gap: 10`

论文依据：

- 论文式 (3) 把 easy 样本的强制回看条件设为“至少 10 个 epoch 未被使用”
- Table 5(b) 显示 `10` 在精度和速度之间的平衡最好
- 论文在 4.4.4 中明确指出：`5` 太频繁，`15` 或 `20` 会因为回看太晚而导致精度下降

调整建议：

- 默认建议保持 `10`
- 如果你发现 easy 样本遗忘更明显，可以收紧到 `8`，但一般不建议比 `5` 更小
- 如果你只追求更高训练速度，可以放宽到 `12 ~ 15`，但要接受一定精度风险

#### 6. `moderate_gap: 3`

论文依据：

- 论文式 (7) 对 moderate 样本使用“至少 3 个 epoch 未使用就强制覆盖”的策略
- Table 5(c) 显示 `3` 最稳
- 论文在 4.4.4 中指出：`2` 会带来不必要的重复访问，`5` 会削弱 coverage 并降低泛化

调整建议：

- 默认建议保持 `3`
- 如果 moderate 样本数量不大、波动却很明显，可以短一点，试 `2`
- 如果 moderate 样本特别多、训练成本压力大，可以放宽到 `4`，但一般不建议直接到 `5`

#### 7. `update_interval: 5`

论文依据：

- 论文第 3.4 节和式 (13)(14) 明确写的是 warm-up 后每 `5` 个 epoch 更新一次 sufficiency 状态
- Table 5(d) 显示 `5` 是最优平衡点
- 论文 4.4.4 指出：`1` 虽然也能保精度，但更新成本过高；`10` 或 `15` 会因为状态过旧而掉点

调整建议：

- 默认建议保持 `5`
- 如果你只做小规模快速验证，可以临时改成 `10` 来减少 refresh 开销
- 如果你做的是特别短的训练，或者训练前几十个 epoch 变化很快，可以考虑 `3`，但通常没有必要降到 `1`

#### 8. `warmup_epochs: 5`

论文依据：

- 论文只明确说明“after warm-up”再开始周期性更新，没有单独给出 warm-up 长度的消融表

这里需要明确一点：

- `warmup_epochs: 5` 更偏向当前实现里的工程默认值
- 这和论文思想是一致的，但不是论文里单独验证出来的唯一最优值

调整建议：

- 默认建议先用 `5`
- 如果你的总 epoch 本来就不多，例如几十个 epoch 就结束，可以试 `3`
- 如果你的训练前期增强特别重、loss 和指标前期很不稳定，可以试 `8 ~ 10`

如何理解：

- `warmup_epochs` 太短：AFSS 可能过早依据不稳定的早期指标分桶
- `warmup_epochs` 太长：AFSS 启动太晚，提速收益会被吃掉

#### 9. `review_force_cap_ratio: 0.5`

论文依据：

- 论文式 (6) 明确限制 easy 样本中的强制回看部分满足 `E1 <= 0.5 * 0.02 * |D1|`
- 也就是强制回看的 easy 样本，最多占 easy 总采样预算的一半

调整建议：

- 如果你想尽量贴近论文设置，建议保持 `0.5`
- 一般不建议超过 `0.5`
- 如果你希望 easy 样本回看更随机、更偏多样性，可以降到 `0.3 ~ 0.4`

如何理解：

- 值越大：越偏向“防遗忘”
- 值越小：越偏向“维持 easy 样本的随机覆盖”

#### 10. 一个实用的调参顺序

如果你准备做参数扫描，建议按下面顺序来：

1. 先固定默认值，跑出一个 AFSS baseline
2. 先调 `easy_review_gap`、`moderate_gap`、`update_interval`
3. 再看 refresh 后 easy/moderate/hard 的数量分布是否合理
4. 只有在分桶明显失衡时，再调 `easy_threshold` 和 `moderate_threshold`
5. 最后再微调 `easy_ratio`、`moderate_ratio`、`review_force_cap_ratio`

经验上：

- 精度掉得多，优先往“更保守”方向调：提高阈值、提高 moderate 覆盖、缩短 gap、缩短 update interval
- 速度收益不明显，优先往“更激进”方向调：降低 easy/moderate 覆盖、拉长 easy gap、适当增大 update interval

如果你只想记一个最重要的结论，可以记这个：

> 按论文原设定，`easy_review_gap=10`、`moderate_gap=3`、`update_interval=5` 是最有实证支撑、最不建议优先改坏的一组参数；`warmup_epochs=5` 则更适合作为工程起点再按训练总长度微调。

---

## 6. `generate_afss_yml.py` 生成结果的几个特点

如果你是通过脚本自动生成的，通常会有下面这些特点：

### 6.1 它不会重写原训练配置的大部分内容

脚本采用的是“继承原配置 + 局部覆盖”的思路，所以像下面这些内容一般会继续沿用原配置：

- 模型结构
- optimizer
- epoch 数
- 原训练 dataloader 的其它设置
- 原训练增强策略

也就是说，它主要只补 AFSS 相关部分，不会把整份基线配置展开重写一遍。

### 6.2 它会给 refresh dataloader 自动换成轻量 transforms

脚本生成的 `afss_update_dataloader` 默认只保留：

```yaml
transforms:
  type: Compose
  ops:
    - {type: Resize, size: [640, 640]}
    - {type: ConvertPILImage, dtype: 'float32', scale: True}
```

这是为了让 refresh 打分尽量稳定，也尽量省开销。

### 6.3 它会尽量复用原训练 loader 的基础参数

比如：

- `num_workers`
- `pin_memory`
- `batch_size` 或 `total_batch_size`

这些参数会尽量从原 `train_dataloader` 继承过来；如果原配置里没有，就会使用脚本里的默认值。

### 6.4 它支持检测和分割两类配置

脚本会根据配置内容判断是不是分割任务。  
如果是分割任务，会把训练集和 refresh 数据集的 `return_masks` 处理成 `True`。

---

## 7. 示例：DEIM 配置如何扩展到 AFSS

原始配置：

- [configs/deim/deim_hgnetv2_n_custom.yml](/root/code/project/DEIM/configs/deim/deim_hgnetv2_n_custom.yml)

AFSS 配置：

- [configs/deim/deim_hgnetv2_n_custom_afss.yml](/root/code/project/DEIM/configs/deim/deim_hgnetv2_n_custom_afss.yml)

### 7.1 这个例子的特点

这个配置相对普通 DFINE 基线多了：

- DEIM 的增强策略
- `Mosaic`
- `mixup_epochs`
- `flat_epoch / no_aug_epoch`

所以扩展 AFSS 时，要尽量保留它原来的训练增强逻辑。

### 7.2 扩展时主要改了什么

#### 改动 1：保持继承原始配置

```yaml
__include__: [
  '../dfine/dfine_hgnetv2_n_custom.yml',
  '../dataset/custom_detection.yml',
  '../base/deim.yml'
]
```

#### 改动 2：训练集外包一层 `AFSSDataset`

```yaml
train_dataloader:
  dataset:
    type: AFSSDataset
    dataset:
      type: CocoDetection
      ...
```

#### 改动 3：训练 dataloader 保留原来的复杂增强

例如：

```yaml
transforms:
  type: Compose
  ops:
    - {type: Mosaic, ...}
    - {type: RandomPhotometricDistort, p: 0.5}
    - {type: RandomZoomOut, fill: 0}
    - {type: RandomIoUCrop, p: 0.8}
    - {type: SanitizeBoundingBoxes, min_size: 1}
    - {type: RandomHorizontalFlip}
    - {type: Resize, size: [640, 640]}
    - {type: SanitizeBoundingBoxes, min_size: 1}
    - {type: ConvertPILImage, dtype: 'float32', scale: True}
    - {type: ConvertBoxes, fmt: 'cxcywh', normalize: True}
```

#### 改动 4：refresh dataloader 仍然使用轻量 transforms

```yaml
ops:
  - {type: Resize, size: [640, 640]}
  - {type: ConvertPILImage, dtype: 'float32', scale: True}
```

#### 改动 5：增加 `AFSS` 参数块

```yaml
AFSS:
  enabled: True
  dump_refresh_json: False
  easy_threshold: 0.85
  moderate_threshold: 0.55
  ...
```

### 7.3 最适合什么情况

适合：

- 想保留 DEIM 的训练增强策略
- 只把 AFSS 作为一个附加能力接进去
- 不想重写原本已经跑通的训练配置

---

## 8. 最容易踩的坑

### 坑 1：只加了 `AFSS:`，没包 `AFSSDataset`

错误示意：

```yaml
AFSS:
  enabled: True
```

但训练集还是：

```yaml
train_dataloader:
  dataset:
    type: CocoDetection
```

这样不行。  
因为 AFSS 需要 `AFSSDataset` 来切 active subset。

### 坑 2：`afss_update_dataloader` 用成了验证集

一般应该用训练集做 refresh。

原因：

- AFSS 要评估“训练样本的当前难度”
- 不是评估验证集

### 坑 3：refresh dataloader 还保留了强增强

不建议把 `Mosaic`、`MixUp` 这类强增强搬进 `afss_update_dataloader`。

建议 refresh 只保留：

- `Resize`
- `ConvertPILImage`

### 坑 4：路径没有显式覆盖

如果基配置里已经通过 `__include__` 带进了旧路径，
你在 AFSS 配置里最好显式写出：

- `img_folder`
- `ann_file`

这样更稳，不容易被继承链里的旧数据路径污染。

### 坑 5：`dump_refresh_json` 开了，但没看到文件

先确认：

- `AFSS.dump_refresh_json: True`
- 训练确实跑到了 refresh 的 epoch
- 输出目录下是否生成了 `output_dir/afss/refresh_epochXXXX.json`

### 坑 6：直接重复执行脚本，结果报文件已存在

这是脚本的保护行为，不是 bug。  
因为 `generate_afss_yml.py` 默认拒绝覆盖已有 `*_afss.yml`。

---

## 9. 检测任务最小 AFSS 配置示例

如果你只想快速从普通检测配置扩成 AFSS，可以参考下面这个最小版本：

```yaml
__include__: [
  '../dfine/dfine_hgnetv2_n_custom.yml'
]

output_dir: ./outputs/demo_afss

train_dataloader:
  dataset:
    type: AFSSDataset
    dataset:
      type: CocoDetection
      img_folder: /root/code/project/DEIM/dataset/train/images
      ann_file: /root/code/project/DEIM/dataset/train/annotations/data.json
      return_masks: False
      transforms:
        type: Compose
        ops:
          - {type: Resize, size: [640, 640]}
          - {type: ConvertPILImage, dtype: 'float32', scale: True}
          - {type: ConvertBoxes, fmt: 'cxcywh', normalize: True}

afss_update_dataloader:
  type: DataLoader
  dataset:
    type: CocoDetection
    img_folder: /root/code/project/DEIM/dataset/train/images
    ann_file: /root/code/project/DEIM/dataset/train/annotations/data.json
    return_masks: False
    transforms:
      type: Compose
      ops:
        - {type: Resize, size: [640, 640]}
        - {type: ConvertPILImage, dtype: 'float32', scale: True}
  shuffle: False
  total_batch_size: 8
  num_workers: 4
  drop_last: False
  pin_memory: True
  collate_fn:
    type: BatchImageCollateFunction

AFSS:
  enabled: True
  dump_refresh_json: False
  easy_threshold: 0.85
  moderate_threshold: 0.55
  easy_ratio: 0.02
  moderate_ratio: 0.4
  easy_review_gap: 10
  moderate_gap: 3
  update_interval: 5
  warmup_epochs: 5
  review_force_cap_ratio: 0.5
  iou_threshold: 0.5
  conf_threshold: 0.25
  random_seed: 0
```

---

## 10. 一句话总结

最快的方式是：

1. 先用 `python tools/utils/generate_afss_yml.py -c <原始配置>` 生成 `*_afss.yml`
2. 再检查数据路径、输出目录和 `AFSS` 参数
3. 最后直接用新生成的 yml 训练

如果你后面还要继续手工扩展，最关键的一句话就是：

> 保留原始训练配置不动，在新文件里把训练集包成 `AFSSDataset`，再补一个 `afss_update_dataloader` 和一个 `AFSS` 参数块。
