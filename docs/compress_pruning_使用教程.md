# `compress.py` 结构化剪枝使用教程

`compress.py` 用于对已训练的 DEIM 模型做**结构化通道剪枝并立即微调**。它会从验证集取一个真实 batch 建立依赖图，按目标加速比剪枝，检查剪枝后前向是否正常，保存 `prune.pth`，然后在同一命令中继续训练。

项目已经内置 Torch-Pruning 运行时，**不需要**额外执行 `pip install torch-pruning`。

## 1. 开始前的准备

在项目根目录运行命令，并确保以下内容可用：

- 一份训练配置（`-c`），其中的 `train_dataloader` 和 `val_dataloader` 路径正确；剪枝会读取验证集的第一个 batch。
- 一份可信的本地训练权重，通常是 `best_stg1.pth` 或 `best_stg2.pth`；其路径写入 YAML 的 `weights` 字段。
- 可用的 CUDA 环境。下面示例使用项目固定的 PyTorch Conda 环境和第 0 张 GPU。

> `prune.pth` 会序列化完整的剪枝后模型，因此只能加载自己生成或完全可信的本地文件。

以仓库中的检测测试配置和已有权重为例：

```text
配置：tools/tests/dfine.yml
权重：outputs_tests/dfine_notcache_pretrained/best_stg2.pth
```

## 2. 在 YAML 中配置剪枝和微调

推荐先复制训练配置，避免覆盖原训练实验的输出目录：

```bash
cp tools/tests/dfine.yml tools/tests/dfine-prune.yml
```

然后在 `tools/tests/dfine-prune.yml` 顶层添加剪枝字段；已有的 `output_dir` 直接改为下方值，不要重复定义。

```yaml
# ---------- 剪枝与微调配置 ----------
weights: outputs_tests/dfine_notcache_pretrained/best_stg2.pth
output_dir: ./outputs_tests/dfine_prune_1p5x

prune_method: lamp       # random、l1、lamp、group_norm
speed_up: 1.5
iterative_steps: 20
global_pruning: false
prune_finetune: true
```

`prune_finetune: true` 会让 `compress.py` 在剪枝后直接微调；之后 `compress.py` 会直接读取 YAML 中的这些参数。

## 3. 一次执行剪枝和微调

```bash
CUDA_VISIBLE_DEVICES=0 conda run -p /root/code/conda/env/pytorch_2_8_0_py311 \
  python compress.py \
  -c tools/tests/dfine-prune.yml \
  -d cuda:0
```

终端会输出每一步的 FLOPs、参数量和实测 `speed-up`。剪枝完成后会先生成：

```text
outputs_tests/dfine_prune_1p5x/prune.pth
```

随后自动在同一输出目录微调，并照常产生 `last.pth`、`best_stg1.pth` 或 `best_stg2.pth`。使用这些微调后的权重进行验证和部署。

如果指定的输出目录已存在，框架会自动使用递增后的目录，例如 `dfine_prune_1p5x2`；以终端打印的 `output_dir:` 和 `Pruned model saved to` 为准。

`speed_up` 是基于当前验证 batch 统计的 FLOPs 比值。剪枝会在达到目标或完成 `iterative_steps` 次迭代后停止，因此最终实测值可能略高于目标，也可能受模型可剪通道数量限制而未达到目标。

## 4. 剪枝前后 FLOPs/Params 对比图

剪枝完成后（保存 `prune.pth` 之前），会在输出目录额外生成：

```text
outputs_tests/dfine_prune_1p5x/prune_layer_compare.png   # 上图 GFLOPs、下图 Params(M)，蓝色剪枝前、橙色剪枝后
outputs_tests/dfine_prune_1p5x/prune_layer_stats.csv     # 每层剪枝前后数值与下降百分比，末行为 total
```

对比的粒度取决于模型的搭建方式：

| 模型 | 对比粒度 | 示例行名 |
| --- | --- | --- |
| `DEIM`（`engine/deim/deim.py`） | backbone / encoder / decoder 三部分 | `backbone`、`encoder`、`decoder` |
| `DEIM_MG` / `OVDEIM_MG`（`engine/extre_module/tasks.py`） | 与 YOLO 一致，按 YAML 逐层 | `0-StemBlock`、`11-RepNCSPELAN4`、`15-DFINETransformer` |

- 统计使用与剪枝日志相同的 FLOPs 统计方式和同一个验证 batch，因此 CSV 中 `total` 行与终端打印的剪枝前后总 FLOPs/参数量一致。
- 不属于任何 YAML 层的部分（如 `OVDEIM_MG` 的 `text_adapter`）会汇总到 `others` 行，保证各行之和等于整模型。
- 剪枝后数值不变的层，通常是被自动保护、不参与剪枝的模块（如 `TransformerEncoderBlock`、decoder）。
- 只在主进程生成；统计或绘图失败只打印 `Skip prune layer comparison` 警告，不影响 `prune.pth` 保存和后续微调。
- 不需要时在 YAML 顶层设置 `prune_plot: false`，或在命令行追加 `-u prune_plot=False`。

## 5. 参数说明

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `weights` | 无 | 可信的基础 checkpoint。未提供时按 YAML 创建模型，不会自动查找已有训练权重。 |
| `output_dir` | YAML 中原有值 | 剪枝结果目录。 |
| `prune_method` | `lamp` | 剪枝重要性算法：`random`、`l1`、`lamp`、`group_norm`。 |
| `speed_up` | `2.0` | 目标 FLOPs 加速比，必须大于 `1`。 |
| `iterative_steps` | `20` | 最大迭代剪枝次数。 |
| `global_pruning` | `false` | 设为 `true` 时在全模型范围内统一选择待剪通道。 |
| `prune_finetune` | `false` | 设为 `true` 时，保存 `prune.pth` 后立刻继续训练；本教程推荐始终设为 `true`。 |
| `prune_plot` | `true` | 剪枝后在输出目录保存逐层 FLOPs/Params 对比图与 CSV，见第 4 节。 |
| `epoches` | YAML 中原有值 | 微调训练轮数。 |

上述字段均应写在 YAML 顶层；常规剪枝不需要在命令行重复指定。

`group_hessian` 和 `group_taylor` 需要额外的校准流程，当前入口会明确拒绝这两种方法。

## 6. 验证剪枝结果

微调完成后，可以用对应的best权重进行 test-only 验证：

```bash
  python train.py \
  -c tools/tests/dfine-prune.yml \
  --test-only \
  -p outputs_tests/dfine_prune_1p5x/best_stg2.pth \
  -d cuda:0 \
  --output-dir outputs_tests/dfine_prune_1p5x_eval
```

该路径同样适用于检测、实例分割、OBB 和项目中的多模态配置：入口会从各自验证集读取真实输入，不需要手动构造 RGB、第二模态或文本输入。

## 7. 常见问题

### `Pruning made no measurable channel/FLOPs change`

当前模型没有产生有效结构变化。确认基础权重与 YAML 匹配，并尝试增大 `iterative_steps` 或适度提高 `speed_up`；不要把只生成文件但没有 FLOPs 变化的结果当作成功剪枝。

### 剪枝后出现 shape 或 groups 相关错误

入口会在剪枝后立即前向检查，并在可定位时自动回退、保护触发结构错误的模块后重试。若仍失败，请保留完整报错、配置和权重来源。

### 需要安装 `torch-pruning` 吗？

不需要。运行时已经位于 `engine/prune/torch_pruning`，不要额外安装同名依赖以免混用版本。`engine.prune` 导入时会自动把内置运行时注册为 `sys.modules['torch_pruning']`，因此代码里裸写 `import torch_pruning` 拿到的也是内置副本；若进程里已提前加载过官方包，会打印警告提示不要混用。
