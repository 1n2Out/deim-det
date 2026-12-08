# RTDETRV3 训练策略流程

本文说明 RT-DETRv3 的三项训练期策略：**O2M-C**、**MGSA** 与 **O2M-T**。三者相互独立：O2M-C 和 O2M-T 是两种不同位置的一对多监督，**MGSA 仍是 O2O 监督，不属于 O2M 分配**。代码和配置中统一使用 `MGSA` / `mgsa_*`（非 `MSGA`）。它们只在 `model.train()` 生效；`model.eval()`、验证、预测、导出均沿用原有单组 O2O decoder，因此不改变部署图和 NMS-free 推理流程。

## 1. 为什么需要 O2M

DETR 系列主分支通常使用 Hungarian matching（一对一，O2O）：一个 GT 最多只和一个 query 匹配。设预测集合为 \(\mathcal P\)，GT 集合为 \(\mathcal G\)，匹配可写为：

\[
\pi^*=\arg\min_{\pi\in\Pi}\sum_{(i,j)\in\pi}\mathcal C(p_i,g_j),
\]

其中 \(\pi\) 是一对一匹配集合，\(\mathcal C\) 是分类与框回归的代价。它保留了端到端去重预测的特点，但 encoder 的多尺度特征只得到很稀疏的正样本监督。

O2M 的思想是：**同一个 GT 可以选择多个高质量预测作为正样本**。本实现中，O2M-C 将它用于 encoder dense anchor，O2M-T 将它用于 decoder query；MGSA 则保留一个 GT 至多匹配一个 query 的 O2O 规则，只增加并扰动 O2O group。

```mermaid
flowchart TD
    I[输入图像] --> B[Backbone]
    B --> E[Hybrid Encoder 多尺度特征]
    E --> D[Decoder 主 O2O 组]
    D --> H[Hungarian O2O 匹配与主损失]
    E --> M[MGSA 辅助 O2O 组]
    M --> HM[同 GT 的独立 O2O 损失]
    E --> OT[Decoder O2M-T 组]
    OT --> HT[重复 GT 的 O2M-T 损失]
    E --> C[O2M-C CNN 辅助头]
    C --> A[Task-Aligned O2M 分配]
    A --> L[VFL / DFL / OBB 损失]
    H --> S[总训练损失]
    HM --> S
    HT --> S
    L --> S
    S --> G[反向传播]
```

## 2. 三项策略的原理边界

RT-DETRv3 的训练期分支由下表组成：

| 论文术语 | 作用位置 | 目标 | 本仓库状态 |
| --- | --- | --- | --- |
| O2M-C | encoder 多尺度特征 | 用 CNN dense head 强化 encoder | 已实现 |
| MGSA | decoder query | 构造额外 O2O query group，并扰动其自注意力 | 已实现 |
| O2M-T | decoder query | 复制 GT 后对同一目标进行一对多匹配 | 已实现 |

### 2.1 一眼区分

| 策略 | 监督位置 | 一个 GT 对应的正样本 | 核心机制 | 不是什么 |
| --- | --- | --- | --- | --- |
| O2M-C | encoder 多尺度特征 | 多个 dense anchor | CNN head + Task-Aligned top-k | 不是 decoder query 分支 |
| MGSA | decoder query | 每个 group 内最多一个 query | 额外 O2O group + 随机自注意力屏蔽 | 不是 O2M，不复制 GT |
| O2M-T | decoder query | 多个 query | 复制 GT 后继续用 Hungarian matching | 不是 dense anchor Task-Aligned 分配 |

### 2.2 O2M-C：在 encoder 上做稠密一对多监督

encoder 的每个空间位置都经 CNN head 预测类别和框。`TaskAlignedAssigner` 为每个 GT 选择 top-k 高质量 anchor，因此一个 GT 同时监督多个位置；分类质量由 IoU/ProbIoU 调制，并计算 VFL、DFL（OBB 另有 ProbIoU 与 angle）损失。它直接增强 encoder 特征，不新增 decoder query，也不参与 Hungarian matcher。

### 2.3 MGSA：多组扰动的 O2O decoder 训练

MGSA 为同一批 GT 新增若干独立 decoder query group。每组依旧对原始 GT 做普通 Hungarian O2O matching，所以单个 GT 在**同一个 group 内**最多匹配一个 query。其作用是让共享 decoder 在多组、相互隔离且自注意力被随机扰动的 query 上学习，不改变 O2O 的匹配语义。

### 2.4 O2M-T：在 decoder 上通过复制 GT 做一对多监督

O2M-T 新增一组 decoder query，并将每张图的实例 GT 复制 `o2m_repeat` 次。Hungarian matcher 仍是一对一算法，但匹配对象已经包含同一 GT 的多个副本，故多个 query 可分别匹配这些副本，形成 decoder 侧 O2M。这与 O2M-C 的 dense anchor top-k 是不同路径。

论文总损失记为：

\[
\mathcal L_{paper}=\alpha\mathcal L_{aux}+\beta\mathcal L_{o2o}+\gamma\mathcal L_{o2m},
\]

其中 \(\mathcal L_{aux}\) 对应 O2M-C，\(\mathcal L_{o2o}\) 包括主 O2O 与 MGSA O2O 组，\(\mathcal L_{o2m}\) 对应 decoder O2M-T。论文默认 \(\alpha=\beta=\gamma=1\)。

当前实现将主组和每个 MGSA 组的损失平均，并单独加入 O2M-T、O2M-C：

\[
\mathcal L_{DEIM}=\frac{\mathcal L_{main}+\sum_{i=1}^{G}\mathcal L_{mgsa,i}}{1+G}+\lambda_t\mathcal L_{O2M-T}+w_c\mathcal L_{O2M-C}.
\]

`G` 为 `mgsa_groups`；`\lambda_t` 为 criterion 的 `o2m_t_loss_weight`。`w_c` 来自 `weight_dict` 中的 `loss_o2m_c`（水平框/分割）或 `loss_o2m_obb_c`（OBB）；未声明时实现回退为 1，当前没有独立的 `o2m_c_loss_weight` 参数。

## 3. 配置开关与适用模型

decoder 共有以下新增参数：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `mgsa_groups` | `0` | 额外 O2O query group 数；`0` 时不开启 MGSA |
| `mgsa_num_queries` | `null` | 每个 MGSA 组的 query 数列表；必须有 `mgsa_groups` 个正整数，例如 `[300, 450]`；为空则各组均为 `num_queries` |
| `mgsa_num_denoising` | `null` | 所有 MGSA 组共用的 denoising query 数；为空或 `0` 时复用 `num_denoising` |
| `mgsa_mask_ratio` | `0.1` | MGSA query-to-query 随机屏蔽比例，取值为 \([0,1)\) |
| `o2m_t` | `false` | 是否添加 decoder O2M-T 组 |
| `num_queries_o2m` | `450` | O2M-T query 数 |
| `o2m_repeat` | `4` | 每个 GT 在 O2M-T loss 中的复制次数 |
| `o2m_t_loss_weight` | `1.0` | O2M-T loss 权重（criterion 参数） |

已接入 `DFINETransformer`、`DFINESegTransformer`、`DEIMV2Transformer`、`RTDETRTransformerv2` 及其 OBB、开放词表/多模态变体。

```yaml
o2m_c: true                    # 水平框 / 分割 O2M-C
# o2m_obb_c: true              # OBB O2M-C；OBB criterion 只消费此键

DFINETransformer:
  mgsa_groups: 3
  mgsa_mask_ratio: 0.1
  o2m_t: true
  num_queries_o2m: 450
  o2m_repeat: 4

DEIMCriterion:
  o2m_t_loss_weight: 1.0
  # 可选：weight_dict: {..., loss_o2m_c: 1.0}
```

上面的根节点开关适用于由 `DEIM_MG` / `OVDEIM_MG` 读取的图结构 YAML。对象式 `DEIM` 配置则使用 `DEIM.o2m_c: true`，且该模型类目前只接入水平框 O2M-C。图结构 YAML 的 OBB 路径必须用 `o2m_obb_c: true`：若误写 `o2m_c`，head 虽会被构造，但 `OBBDEIMCriterion` 不会计算它的 loss。

> `query_select_method: one2many` 只是 encoder proposal 的 top-k 选择方式，不能替代 `o2m_t: true`，也不能开启 O2M-C。

## 4. 训练期 decoder 流程

启用 `mgsa_groups` 或 `o2m_t` 后，decoder 转入 `_forward_rtdetrv3()`。它从相同的 encoder memory 构造多个 query group，并把各组拼接后一次送入 decoder；块对角 attention mask 使不同 group 彼此不可见。然后按原 group 边界切回各自输出：主组留在顶层，MGSA 放入 `mgsa_outputs`，O2M-T 放入 `o2m_t_outputs`。

```mermaid
flowchart LR
    M[Encoder memory] --> Q0[主 O2O group]
    M --> QG[MGSA groups]
    M --> QT[O2M-T group]
    Q0 --> C[拼接 queries]
    QG --> C
    QT --> C
    C --> K[块对角 attention mask]
    K --> D[共享 Decoder]
    D --> O[按 group 切分 outputs]
    O --> P[pred_* 主组]
    O --> G[mgsa_outputs]
    O --> T[o2m_t_outputs]
```

额外组各自拥有 encoder output、分类头和框头；其 proposal 选择输入为 `memory.detach()` 经共享 `map_memory` 映射，因而该选择路径不回传到原 encoder memory。拼接后的所有组仍以未 detach 的 `memory` 做 decoder cross-attention，所以额外组 loss 仍可经共享 decoder 的 cross-attention 回传至 encoder。

## 5. MGSA：多组 O2O 自注意力扰动的实现流程

**匹配原理：**主组沿用原有 query 选择和 denoising 流程。每个 MGSA 组独立生成 proposal query 和可选 denoising query，并以同一批、未复制的 GT 做常规 Hungarian O2O 匹配；它不调用 `repeat_targets()`，也不采用 Task-Aligned top-k。

**扰动原理：**当该组实际生成了 denoising mask 时，代码才会对 MGSA 组的非-denoising query 区域调用 `make_mgsa_query_mask()`：按 `mgsa_mask_ratio` 独立随机生成布尔 mask（不要求对称，对角线始终不屏蔽），denoising mask 保持既有规则。若该组没有 denoising mask（例如 `num_denoising=0`），当前实现的组内 mask 全为可见，`mgsa_mask_ratio` 不生效。

**损失与边界：**各 group 的局部 mask 再由 `build_group_attn_mask()` 拼成块对角矩阵：组内遵循各自 mask，组间全部屏蔽。criterion 对主组和 MGSA 组分别求原有损失后取平均，所以增加组数不会线性放大 O2O 总梯度。MGSA 改变的是 decoder 训练视角与注意力连接，不改变 O2O 的一对一匹配定义。

## 6. O2M-T：复制 GT 的 decoder 一对多监督流程

**query 原理：**O2M-T 额外构造 `num_queries_o2m` 个 query，使用独立的 encoder 头选择 proposal。其组内 attention mask 全为可见，但仍与主组/MGSA 隔离。输出不带 denoising 或 pre-output，只保留正常预测与 auxiliary outputs。

**一对多原理：**criterion 通过 `repeat_targets(targets, o2m_repeat)` 复制每张图中按实例维度存储的 `labels`、`boxes`、`masks`。随后以现有 Hungarian matcher 对扩展后的 GT 集合计算 loss：同一个原始 GT 因有多个副本，可匹配多个 O2M-T query。这避免新增 matcher 或损失函数，同时复用检测、分割和 OBB 的既有监督。

**损失边界：**`DEIMCriterion` 为避免与检测无关的辅助目标被重复放大，会在 O2M-T 前向暂时排除 `ccm`、`densitymap`、`densitycount`、`moe`；`OBBDEIMCriterion` 本身没有这四类 loss。最后所有 O2M-T loss 乘以 `o2m_t_loss_weight` 并追加 `_o2m_t` 后缀。它不使用 O2M-C 的 dense head 和 Task-Aligned assigner。

## 7. O2M-C：encoder 稠密监督的接入流程

图结构 YAML（由 `DEIM_MG` / `OVDEIM_MG` 读取）在根节点声明开关：

```yaml
# 水平框 / 分割 / 部分多模态路径
o2m_c: true

# 旋转框路径
o2m_obb_c: true
```

`engine/extre_module/tasks.py::parse_model()` 从 decoder 的 `f` 记录输入通道，并从 decoder YAML 参数中的 `feat_strides` 截取相同步长。`DEIM_MG` / `OVDEIM_MG` 初始化时据此创建辅助头，避免重复填写 channels；因此启用该分支的图结构 YAML 必须显式提供与 decoder 输入数一致的 `feat_strides`。

前向传播的关键逻辑等价于：

```python
decoder_feats = [y[j] for j in self.decoder.f]
outputs = self.decoder(decoder_feats, targets)
if self.training and self.o2m_c is not None:
    outputs["o2m_c"] = self.o2m_c(decoder_feats)
if self.training and self.o2m_obb_c is not None:
    outputs["o2m_obb_c"] = self.o2m_obb_c(decoder_feats)
```

**训练边界：**O2M-C 和 decoder **读取同一组 encoder 特征**，但各自计算预测。它不新建 decoder query group，也不会出现在 `mgsa_outputs` / `o2m_t_outputs`。`model.eval()` 时不会产生 `o2m_c` / `o2m_obb_c`，所以验证、预测、导出和部署不增加该分支的参数计算。

> `query_select_method: one2many` 是 decoder 的 query 选择选项，不能替代顶层 `o2m_c: true`；是否启用本文件讨论的 CNN 辅助分支，只取决于后者。

## 8. O2M-C Head：多尺度特征变成 dense prediction

输入是 \(L\) 个特征图：

\[
F_l\in\mathbb R^{B\times C_l\times H_l\times W_l},\quad l=1,\ldots,L.
\]

每个尺度依次经过 `3x3 Conv + BatchNorm + SiLU`，再接两个 `1x1 Conv`：

- 分类头：输出 \(N_c\) 个类别 logits；
- DFL 回归头：输出 \(4(R+1)\) 个 logits，\(R=\texttt{reg_max}\)。

展平并拼接所有尺度后，水平框 head 的输出形状为：

\[
\texttt{pred\_logits}\in\mathbb R^{B\times A\times N_c},\qquad
\texttt{pred\_distri}\in\mathbb R^{B\times A\times4(R+1)},
\]

其中 \(A=\sum_l H_lW_l\) 是所有 dense anchor 的数量。当前 `O2MCHead` / `O2MCOBBHead` 均以构造器默认 `reg_max=16` 创建，图结构包装层没有将 decoder 的 `reg_max` 传入；故这里的 \(R\) 当前固定为 16，可能与 decoder 自身的 `reg_max` 不同。OBB head 额外输出：

\[
\texttt{pred\_angle}\in\mathbb R^{B\times A\times1}.
\]

角度实现为：

\[
\theta=(\sigma(z_\theta)-0.25)\cdot \texttt{angle\_factor}.
\]

## 9. Anchor 与 DFL 框解码

对 stride 为 \(s_l\) 的第 \(l\) 个特征图，网格坐标 \((x,y)\) 对应的像素 anchor center 为：

\[
a_{l,x,y}=((x+0.5)s_l,(y+0.5)s_l).
\]

每个边 \(u\in\{l,t,r,b\}\) 预测 \(R+1\) 个离散 bin。令其 logits 为 \(z_{u,k}\)，则：

\[
P_{u,k}=\operatorname{softmax}(z_u)_k,\qquad
d_u=\sum_{k=0}^{R}kP_{u,k}.
\]

水平框在像素坐标系中的解码结果为：

\[
\hat b=(a_x-sd_l,\ a_y-sd_t,\ a_x+sd_r,\ a_y+sd_b).
\]

这一步用于计算分配时的 IoU；真正的 DFL 监督仍作用于每条边的离散分布。

## 10. Task-Aligned 一对多正样本分配

`TaskAlignedAssigner`（水平框）和 `RotatedTaskAlignedAssigner`（OBB）不使用 Hungarian matching。对 GT \(g_j\) 和 anchor 预测 \(p_i\)，先要求 anchor center 位于 GT 内部，然后计算 alignment metric：

\[
m_{ji}=\mathbb 1[a_i\in g_j]\cdot s_{ij}^{\alpha}\cdot o_{ij}^{\beta},
\]

其中：

- \(s_{ij}\)：预测在 GT 类别 \(j\) 上的 sigmoid 分类分数；
- \(o_{ij}\)：水平框为 IoU，OBB 为 ProbIoU；
- 当前默认 \(\alpha=0.5\)、\(\beta=6\)。

随后每个 GT 选择 \(m_{ji}\) 最大的 top-k（默认 10）个 anchor。若一个 anchor 被多个 GT 选中，代码将它归给 overlap 最大的 GT。水平框实现以分配后的 IoU 作为该正样本类别的质量目标 \(q_i\)；OBB 在 inside 判定前会将小于最小特征步长的 GT 宽高临时提升到第二个步长（只有一个尺度时仍用第一个步长），再按正样本 metric 做归一化：

\[
q_i=\max_j\left(\frac{m_{ji}\cdot\max_{i'}o_{ji'}}{\max_{i'}m_{ji'}+\varepsilon}\right).
\]

未选中的 anchor 是背景，其所有类别质量目标均为 0。

> 与论文差异：论文 O2M-C 描述为训练早期 ATSS、后期切换 TaskAlign；本仓库为最小实现，固定使用 TaskAligned 分配，没有 ATSS 调度。

## 11. 水平框 O2M-C 损失

### 11.1 Varifocal Loss（VFL）

令 \(p=\sigma(z)\) 为分类概率，\(q\in[0,1]\) 为分配得到的质量目标。当前实现的权重为：

\[
w=\alpha_{vfl}p^{\gamma_{vfl}}(1-q)+q,
\]

\[
\mathcal L_{VFL}=\frac{1}{N}\sum w\cdot \operatorname{BCEWithLogits}(z,q),
\]

默认 \(\alpha_{vfl}=0.75\)、\(\gamma_{vfl}=2\)，\(N\) 为跨卡同步后的质量分数和，并截断为至少 1。高 IoU 正样本因 \(q\) 更大而获得更强监督。

### 11.2 Distribution Focal Loss（DFL）

将 GT 到 anchor 四边的距离除以 stride，得到连续目标 \(d^*\)，并截断到 \([0,R-10^{-2}]\)。令 \(l=\lfloor d^*\rfloor\)、\(r=l+1\)，则每条边的插值 DFL 为：

\[
\mathcal L_{DFL}(d^*)=(r-d^*)\operatorname{CE}(z,l)+(d^*-l)\operatorname{CE}(z,r).
\]

四条边的损失以正样本质量 \(q_i\) 加权后求和。当前水平框辅助分支为：

\[
\mathcal L_{O2M-C}=\mathcal L_{VFL}+\mathcal L_{DFL}.
\]

空 GT 或没有正样本时，仍保留有限的背景 VFL；不会对不存在的回归目标计算 DFL。

## 12. OBB O2M-C 的额外部分

OBB 输入 GT 格式为归一化 \((c_x,c_y,w,h,r)\)。DFL 的期望距离先在 grid 坐标系中解码，再按 \(\theta\) 旋转：

\[
o_x=(d_r-d_l)/2,\qquad o_y=(d_b-d_t)/2,
\]

\[
\hat c_x=a_x+o_x\cos\theta-o_y\sin\theta,
\]

\[
\hat c_y=a_y+o_x\sin\theta+o_y\cos\theta,
\]

\[
\hat w=d_l+d_r,\qquad \hat h=d_t+d_b.
\]

在 VFL 和 DFL 之外，OBB loss 还包含：

\[
\mathcal L_{ProbIoU}=\frac{1}{N}\sum_i q_i\bigl(1-\operatorname{ProbIoU}(\hat b_i,b_i^*)\bigr),
\]

\[
w_{ar}=\exp\left(-\frac{\log^2((w^*+\varepsilon)/(h^*+\varepsilon))}{9}\right),
\]

\[
\Delta\theta=\theta-\theta^*-\operatorname{round}\left(\frac{\theta-\theta^*}{\pi}\right)\pi,
\]

\[
\mathcal L_{angle}=\frac{1}{N}\sum_i q_iw_{ar}\sin^2(2\Delta\theta).
\]

最终：

\[
\mathcal L_{O2M-OBB-C}=\mathcal L_{VFL}+\mathcal L_{ProbIoU}+\mathcal L_{DFL}+\mathcal L_{angle}.
\]

## 13. 三种策略如何共同训练

criterion 在进入 matcher 前排除 `mgsa_outputs`、`o2m_t_outputs` 和 O2M-C 输出；随后分别处理各组，分配方式互不混淆：

| 分支 | 预测来源 | 目标 | 分配 / 监督 |
| --- | --- | --- | --- |
| 主分支 | Transformer decoder queries | 原始 GT | Hungarian O2O |
| MGSA | 独立 encoder 头选出的 query | 原始 GT | Hungarian O2O，损失与主组平均 |
| O2M-T | 独立 encoder 头选出的 query | `o2m_repeat` 倍 GT | Hungarian O2M，损失乘 `o2m_t_loss_weight` |
| O2M-C | encoder 多尺度 dense anchors | 原始 GT | Task-Aligned top-k + VFL/DFL（OBB 另含 ProbIoU/angle） |

主分支、各 decoder auxiliary outputs 和 denoising outputs 继续使用既有损失逻辑。O2M-C 与 decoder 扩展分支均仅在训练期产生，因此推理输出格式保持不变。

## 14. 代码索引

| 文件 | 职责 |
| --- | --- |
| `engine/deim/o2m_c.py` | O2M-C / OBB head、Task-Aligned 分配、VFL/DFL/OBB 损失 |
| `engine/deim/rtdetrv3_supervision.py` | MGSA block attention mask、随机 query mask、GT 复制 |
| `engine/deim/deim.py` | 对象式 `DEIM` 的水平框 O2M-C 构造与训练期前向 |
| `engine/deim/dfine_decoder.py`、`engine/deim/dfine_decoder_seg.py` | DFINE / DFINESeg 的 RT-DETRv3 group 前向 |
| `engine/deim/deimv2_decoder.py`、`engine/deim/rtdetrv2_decoder.py` | DEIMV2 / RT-DETRv2 的 RT-DETRv3 group 前向 |
| `engine/obbdeim/decoder.py`、`engine/ovdeim/` | OBB 与开放词表/多模态变体接入 |
| `engine/extre_module/tasks.py` | YAML 开关、head 构造、训练期前向接入 |
| `engine/deim/deim_criterion.py` | 水平框/分割的 MGSA、O2M-T、O2M-C loss 接入 |
| `engine/obbdeim/criterion.py` | OBB 的 MGSA、O2M-T、O2M-C loss 接入 |
