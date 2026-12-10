# MS-HG Block / MS-C2f / ESCUB 消融实验

## 模块与开关

| 论文名称 | Python 类 | YAML 开关 | 启用范围 |
|---|---|---|---|
| Multi-Scale High-performance GPU Network Block，MS-HG Block | MS_HGBlock | HGNetv2.use_ms_hg | B0 stage3/4 的 LightConv 改为 Partial_Conv；所有 stage 的 HG 聚合使用 SimAM |
| 多尺度上下文 C2f 模块，Multi-Scale Context C2f Module，MS-C2f | MSC2f | HybridEncoder.use_ms_c2f | FPN、PAN 的融合块均使用 C3k2_Block + DWR |
| 高效通道移位上采样模块，ESCUB | ESCUB | HybridEncoder.use_escub | FPN 最近邻插值改为 EUCB_SC |

唯一训练配置的三个开关默认均为 true；将三个开关改为 false 即为基线。它们接入对象式 DEIM 的 HGNetv2 / HybridEncoder；
DEIM_MG、OVDEIM_MG 的模型图以及其他自定义主干/编码器不自动启用这些开关。

## 与 DEIM0609 的对应关系

- MS-HG：保持原始 Stem、stage 下采样、HG 拼接和残差。Partial_Conv 使用 n_div=4，且只替换 light_block=True 的内部卷积；开启时聚合固定为 SimAM（优先于 agg）。B0 共 5 个 MS_HGBlock，其中 stage3/4 共 9 层 Partial_Conv。
- MS-C2f：保留 C3k2 的 C2f 式分流与拼接，c3k=True，e=0.5；内部 C3k_Block 的两个子块均为 DWR。DWR 的膨胀率为 1/3/5。depth_mult=0.5 时外层 n=round(1.5)=2；每个融合块包含 4 个 DWR。
- 旧配置的 expansion=0.34 没有传给 C3k2_Block；本实现保留这一行为。关闭 MS-C2f 时 expansion 继续控制原始融合块。
- ESCUB 直接复用 EUCB_SC：2倍最近邻上采样、深度卷积/BN/ReLU、通道重排与四方向循环位移、1×1 卷积。groups=通道数的原 channel_shuffle 本身不产生额外通道排列，仍保留原行为。
- 两层输入为 P4/P5（stride 16/32），故有 1 个上采样模块、1 个 FPN 融合块和 1 个 PAN 融合块。
- 命名是实验标识，不代表已有性能提升结论。

## 唯一训练配置

完整方案、基线和所有消融统一编辑 `configs/brisc2025/deim_brisc2025.yml`，
训练命令始终为：

```powershell
python train.py -c configs/brisc2025/deim_brisc2025.yml --seed 0
```

模型固定为 **DEIM-D-FINE-N（HGNetv2-B0）**：P4/P5 双尺度、hidden_dim=128、3 层 DFINE 解码器。
固定结构复用 `configs/deim/deim_hgnetv2_n_custom.yml`，BRISC 数据路径集中在
`configs/dataset/brisc2025_detection.yml`，从 `deim-det` 项目根目录读取 `../datasets/det/brisc2025_detection/`。不再提供独立的消融训练配置。

日常在唯一训练配置中调整以下内容：

| 参数 | 用途 | 当前值 |
|---|---|---|
| HGNetv2.use_ms_hg | MS-HG Block 开关 | true |
| HybridEncoder.use_ms_c2f | MS-C2f 开关 | true |
| HybridEncoder.use_escub | ESCUB 开关 | true |
| output_dir | 结果输出目录，每组实验单独设置 | outputs/brisc2025/full |
| epoches | 总训练轮数，保留框架字段拼写 | 160 |
| train_dataloader.total_batch_size | 所有 GPU 的训练总 batch size | 16 |
| val_dataloader.total_batch_size | 验证总 batch size | 16 |
| train_dataloader.num_workers / val_dataloader.num_workers | 数据加载进程数 | 0 |
| optimizer.lr | 默认学习率 | 0.0008 |
| optimizer.params 第一组的 lr | 主干学习率，第二组通过 YAML 锚点复用 | 0.0004 |
| optimizer.weight_decay | 权重衰减 | 0.0001 |
| use_amp / use_ema | AMP / EMA | false / true |
| checkpoint_freq / print_freq | 权重保存轮数间隔 / 日志 batch 间隔 | 20 / 50 |

三个开关全 true 为完整方案，全 false 为基线；其他 true/false 组合用于单模块或组合消融。
例如，仅启用 MS-C2f 时设置：

```yaml
output_dir: outputs/brisc2025/ms_c2f
HGNetv2:
  use_ms_hg: false
HybridEncoder:
  use_ms_c2f: true
  use_escub: false
```

训练阶段参数也在同一个文件中：`flat_epoch=78`、`no_aug_epoch=12`、`warmup_iter=2000`，
训练 transforms 的 `policy.epoch=[4,78,148]`、`mixup_epochs=[4,78]`、`stop_epoch=148`。
YAML 的 `&` 定义锚点、`*` 复用数值，修改平坦阶段或增强阶段的分界时，其引用会一起更新。
**修改 epoches 后，还应手动调整阶段分界，保持 stop_epoch = epoches - no_aug_epoch；这些值不会自动按总轮数计算。**
例如改为 100 轮、最后 12 轮关闭增强时，可设 flat_epoch=48、policy.epoch=[4,48,88]；对应的 MixUp 结束和 stop_epoch 会通过锚点同步。
AMP 可用命令行 `--use-amp` 开启；默认保持 FP32。多卡时总 batch size 应能被 GPU 进程数整除。

数据保留 glioma / meningioma / pituitary 三类，no_tumor 为空框负样本；训练用 train，调参用 val。
每组实验修改 `output_dir`。新训练遇到已有目录时会自动递增，后续权重路径以实际输出为准。

## 恢复训练与最终测试

恢复或测试之前，先将主配置的三个开关设回训练该权重时的组合。

```powershell
python train.py -c configs/brisc2025/deim_brisc2025.yml --seed 0 -r outputs/brisc2025/full/last.pth
python train.py -c configs/brisc2025/deim_brisc2025_test.yml --test-only -r outputs/brisc2025/full/best_stg2.pth
```

测试配置只是继承当前主配置并将评估集切换到 test，模块开关与输出目录均沿用主配置，
评估程序自动为输出目录追加 `_eval`。它不用于训练。
也可以始终使用同一主配置，通过命令行切换测试集：

```powershell
python train.py -c configs/brisc2025/deim_brisc2025.yml --test-only -r outputs/brisc2025/full/best_stg2.pth -u val_dataloader.dataset.ann_file=../datasets/det/brisc2025_detection/annotations/instances_test.json
```

验证配置和所有开关组合：

```powershell
python -B -m pytest -q -p no:cacheprovider tests/test_research_ablation.py
```

配置测试不导入完整训练框架；模型前向/反向测试需要 PyTorch 和项目训练依赖。
本机缺少 PyTorch，模型测试会明确跳过，未启动训练。
