# DQS-OBB 相对于 DQS 的方法差异与论文写作说明

本文面向论文的方法描述、实现细节和实验设计，以当前仓库代码为依据。对照对象是水平框检测版 `DQSDFINETransformer`，扩展版本是 `DQSOBBDFINETransformer`。分割版不作为本文的直接对照。

当前版本的核心变化是：将目标的宽高和方向编码到旋转椭圆高斯监督中，并将 DQS 特征增强与 query 选择机制接入现有 OBB D-FINE 解码器。旋转框回归、旋转几何匹配和角度去噪来自已有 OBB 实现，应与本次新增的密度监督区分描述。

本文记录的是已落地代码，而非先前计划中的全部设计。尤其是密度输出激活、损失归一化、动态 query mask 和 warmup 状态，当前实现仍有边界，见第 6 节。

## 1. 代码与差异定位

| 内容 | DQS | DQS-OBB |
| --- | --- | --- |
| 解码器 | `engine/deim/dqs_dfine_decoder.py` | `engine/obbdeim/dqs_decoder.py` |
| 预测框 | 四维 `(cx, cy, w, h)` | 五维 `(cx, cy, w, h, a)` |
| 密度目标 | 中心点固定圆形高斯，默认 `sigma=15` | 由中心、宽高和角度确定的旋转椭圆高斯 |
| 密度生成器 | `DensityMapGenerator` 的 `gaussian` | 同一生成器的 `rotated_gaussian` |
| 特征增强 | `LightDMG`、`MultiScaleFeature`、`CGFE` | 直接复用这三个组件 |
| 位置编码 MLP 输入 | 4 维 | 5 维，继承 OBB 解码器 |
| Encoder / pre 框头 | 输出 4 维 | 输出 5 维，继承 OBB 解码器 |
| 分布回归 | `4*(reg_max+1)` | 仍为 `4*(reg_max+1)`，角度由独立 head 预测 |
| 密度排序归一化 | 整个 batch 的最大值 | 每张图的最大值，下限 `1e-6` |
| 密度 token 形状 | `.squeeze()` | `.squeeze(-1)`，保留 batch 维 |
| 无效锚点过滤 | TopK 未显式排除无效锚点 | 将非有限锚点对应的排序值设为负无穷 |
| 动态 query 数 | 密度积分乘 `query_factor`，再截断 | 同一规则，当前 s 配置范围 `[100,300]` |
| 匹配与框损失 | 水平框 Hungarian matching、GIoU 等 | OBB Hungarian matching、ProbIoU、周期角度误差 |
| 去噪 | 四维框去噪 | 五维 OBB 去噪，支持角度噪声 |
| 辅助层教师信息 | `teacher_corners`、`teacher_logits` | 额外包含 OBB 的 `teacher_boxes` |

源码入口：

- [DQS 检测版](../engine/deim/dqs_dfine_decoder.py)
- [DQS-OBB](../engine/obbdeim/dqs_decoder.py)
- [密度图生成器](../engine/deim/utils.py)
- [DQS 检测损失](../engine/deim/deim_criterion.py)
- [OBB 损失](../engine/obbdeim/criterion.py)
- [OBB D-FINE 解码器](../engine/obbdeim/decoder.py)
- [现有 OBB 方法说明](OBBDEIM_流程与公式说明.md)

## 2. 沿用的 DQS 主流程

多尺度特征经投影和展平后得到 memory：

$$
M\in\mathbb{R}^{B\times N\times C},\qquad N=\sum_{l=1}^{L}H_lW_l.
$$

从最高分辨率的一层恢复浅层特征 `F_1`，送入轻量密度生成模块 `LightDMG`，得到密度特征 `E` 和预测密度图 `D_hat`：

$$
(E,\widehat D)=\operatorname{LightDMG}(F_1).
$$

`LightDMG` 使用核大小为 `3/5/7/9/11` 的并行分组卷积，再拼接和融合。其密度分支包含卷积、最大池化、双线性上采样、单通道卷积和 Sigmoid。DQS-OBB 未改变这些层，也未新增显式角度输入或角度预测分支到 `LightDMG` 中。

密度特征通过 `MultiScaleFeature` 逐级下采样，`CGFE` 利用这些特征生成空间权重，并对加权后的检测特征施加通道权重：

$$
E_l=\operatorname{MultiScaleFeature}_l(E),\qquad
F'_l=\big(F_l\odot A_s(E_l)\big)\odot A_c\big(F_l\odot A_s(E_l)\big).
$$

这里 `A_s`、`A_c` 分别对应已有空间门控和通道门控。角度信息通过训练时的旋转密度目标监督进入密度分支，推理时由图像特征预测密度图。

## 3. 新增旋转椭圆高斯监督

### 3.1 坐标约定

密度图生成器接收归一化中心与宽高以及弧度角度：

$$
b_i=(c_{x,i},c_{y,i},w_i,h_i,\theta_i).
$$

对于密度图尺寸 `H × W`，转换为：

$$
\mu_i=(Wc_{x,i},Hc_{y,i})^\top,\qquad
w_i^{px}=Ww_i,\qquad h_i^{px}=Hh_i.
$$

训练标注中的角度是 `a_i`，criterion 在生成密度图前计算 `theta_i = angle_factor * a_i`。默认 `angle_factor=pi`。数据变换可能给出负的归一化角度；生成器使用正弦、余弦，允许负弧度。不要将这里的角度描述为一定处于 `[0,1]` 的标注。

### 3.2 椭圆尺度与旋转

当前代码的标准差为：

$$
\sigma_{w,i}=\max\left(\frac{\max(w_i^{px},1)}{6},0.5\right),\qquad
\sigma_{h,i}=\max\left(\frac{\max(h_i^{px},1)}{6},0.5\right).
$$

`w/6`、`h/6` 使高斯的三个标准差大致对应框的半宽和半高。最小标准差 `0.5` 像素用于避免小框退化；这是当前采用的尺度规则，不是实验选出的最优参数。

令旋转矩阵为：

$$
R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix},\qquad
\Sigma_i=R(\theta_i)\operatorname{diag}(\sigma_{w,i}^2,\sigma_{h,i}^2)R(\theta_i)^\top.
$$

对于像素位置 `p=(x,y)`，原始高斯为：

$$
g_i(p)=\exp\left[-\frac12(p-\mu_i)^\top\Sigma_i^{-1}(p-\mu_i)\right].
$$

代码通过逆旋转坐标实现同一计算：

$$
u_i=\cos\theta_i(x-\mu_{x,i})+\sin\theta_i(y-\mu_{y,i}),\qquad
v_i=-\sin\theta_i(x-\mu_{x,i})+\cos\theta_i(y-\mu_{y,i}),
$$

$$
g_i(x,y)=\exp\left[-\frac12\left(\frac{u_i^2}{\sigma_{w,i}^2}+\frac{v_i^2}{\sigma_{h,i}^2}\right)\right].
$$

### 3.3 积分与几何含义

在有限图像网格 `Omega` 上，对每个目标分别归一化，再求和：

$$
G_i(p)=\frac{g_i(p)}{\sum_{q\in\Omega}g_i(q)},\qquad
D^*(p)=\sum_{i=1}^{n}G_i(p).
$$

正常有效标注下，`sum(D*)=n`。边界目标的图外高斯被自然截断，图内部分重新归一化；空标注返回零图。当前计算覆盖整个图像网格，没有额外的椭圆区域裁剪或三个标准差截断。

相比 DQS 中不随宽高和方向变化的圆形核，这一目标图将细长目标的方向和长短轴编码为空间分布。改变非圆形目标的角度会改变高斯方向；角度增加 `pi` 时协方差相同。圆形核的方向不可辨识，因此正方形目标不会仅因角度变化而产生不同的密度目标。

这些是目标图的几何性质。它们不等同于检测网络整体具有旋转等变性，也不能直接证明召回率或精度提升。

## 4. Query 选择与 OBB 解码

### 4.1 密度加权排序

预测密度图通过逐级平均池化对齐到各层 token，展平拼接为 `d_bj`。对 `query_select_method=default`，当前实现为：

$$
z_{b,j}=\max_c S_{b,j,c},\qquad
\widetilde d_{b,j}=\frac{d_{b,j}^{1/T}}{\max(\max_k d_{b,k}^{1/T},\epsilon)},
$$

$$
r_{b,j}=\begin{cases}z_{b,j},&\texttt{iter}<t_0,\\z_{b,j}\widetilde d_{b,j},&\texttt{iter}\ge t_0.\end{cases}
$$

随后将非有限锚点对应的排序值设为负无穷，再选取 `TopK(r_b)`，避免密度调制后选中无效参考框。这一过滤也应用于其他 query 选择分支。当前默认 `T=10`、`epsilon=1e-6`、`t_0=10000`。DQS 原版使用整个 batch 的最大密度值；OBB 版按图归一化，并使用 `.squeeze(-1)` 保留 batch 维。

公式中的 `z` 是原始分类 logit，不是 Sigmoid 概率。当 logit 为负时，乘较小的密度权重可能提高排序值。因此，论文应如实称其为密度调制的 logit 排序，不宜直接声称它总是优先选择高密度区域。`one2many` 和 `agnostic` 分支当前不使用密度权重。

### 4.2 动态 query 数量

每张图根据预测密度积分确定 query 数量：

$$
\widehat n_b=\sum_{p\in\Omega}\widehat D_b(p),\qquad
Q_b=\operatorname{clip}\left(\left\lfloor\alpha\widehat n_b\right\rfloor,Q_{min},Q_{max}\right).
$$

一个 batch 使用 `Q=max_b Q_b` 个 query，并输出 `num_queries_list`。当前 s 配置中 `alpha=3`、`Qmin=100`、`Qmax=300`；DQS 检测类的默认 `Qmax=1500`。上限变化属于本次配置选择，不能归因为旋转高斯本身的必然要求。

### 4.3 五维参考框与角度细化

OBB 版继承 `OBBDFINETransformer` 的五维锚点、位置编码、参考框 attention 和去噪函数。四条边的分布回归仍使用 D-FINE 的积分模块，角度由独立 head 细化：

$$
\widehat b_{xywh}^{(l)}=\operatorname{distance2bbox}\big(r_{xywh}^{initial},\operatorname{Integral}(P^{(l)}),s\big),
$$

$$
\widehat a^{(l)}=\operatorname{sigmoid}\left(f_a^{(l)}(o^{(l)}+\operatorname{detach}(o^{(l-1)}))+\operatorname{logit}(r_a^{(l)})\right).
$$

最终输出 `pred_boxes` 为 `[B,Q,5]`，`pred_corners` 仍为 `[B,Q,4*(reg_max+1)]`。角度不参与这四条边的分布积分。OBB 辅助输出包含 `teacher_boxes`，供已有角度蒸馏损失使用。

旋转参考框 attention 的具体公式与 OBB 基线保持一致，详见配套 OBB 说明。论文不应将这部分描述为 DQS-OBB 新设计的采样机制。

## 5. 当前损失函数

### 5.1 空间密度损失

当前 OBB criterion 对每张预测图做峰值归一化，但保持目标图的积分归一化：

$$
\overline D_b(p)=\frac{\widehat D_b(p)}{\max(\max_q\widehat D_b(q),10^{-6})},\qquad
\mathcal L_{density}=\frac1{BHW}\sum_{b,p}(\overline D_b(p)-D_b^*(p))^2.
$$

DQS 原版则对目标图也做峰值归一化，并在 MSE 中加入低估、高估惩罚权重。OBB 当前使用普通 MSE，没有迁移这些惩罚项。两者既改变了高斯形状，也改变了损失归一化与加权，进行消融时应分别控制。

两种归一化尺度在当前 OBB 空间损失中不一致，不能将其写成预测密度与单位积分目标的直接 MSE。目标图的单位积分性质也不自动保证预测图计数准确；计数依赖下一项监督。

### 5.2 密度计数损失

与 DQS 检测版相同，使用缩放后的 Smooth L1：

$$
\mathcal L_{count}=\frac1B\sum_b\operatorname{SmoothL1}\left(\frac{\sum_p\widehat D_b(p)}{300},\frac{n_b}{300}\right).
$$

这里 `300` 是损失尺度常数，不是高斯核参数。它没有取消 query 数量的最小值、最大值限制。

### 5.3 检测与总损失

检测部分使用已有 OBB 的 VFL、框 L1、周期角度误差、ProbIoU、分布监督及辅助蒸馏。周期角度误差为：

$$
e_\theta=\frac{\left|\operatorname{atan2}(\sin(2\Delta\theta),\cos(2\Delta\theta))\right|}{\kappa},\qquad
\Delta\theta=\kappa(\widehat a-a^*),\quad\kappa=\texttt{angle_factor}.
$$

可将总目标概括为：

$$
\mathcal L=\mathcal L_{OBB}+\lambda_d\mathcal L_{density}+\lambda_c\mathcal L_{count}.
$$

密度图只存在于训练主输出；当前 criterion 在其他输出上返回相应零项，因此这些输出不产生额外密度监督。OBB 推理返回框、logits 和 query 数量列表，不返回密度图。

## 6. 正式论文前必须核对的实现边界

以下内容限定当前代码能够支持的表述，不能用最初计划替代实际实现：

1. **密度头仍为 Sigmoid。** 当前不是 Softplus 或其他无上限非负输出；单像素值受限。空间损失还保留了预测峰值归一化，尚未实现统一积分尺度的直接监督。
2. **排序切换需要足够的 forward 次数。** 默认阈值为 10000；在达到阈值前使用分类 logit 排序。方法介绍和消融需明确阈值与实际训练步数的关系。
3. **Warmup 计数没有持久化。** `iter` 是 Python 属性，每次 forward 增加，包括普通 eval；它没有写入 state_dict，EMA 也不会同步该属性。因此尚不能声称恢复训练和 EMA 具有统一的切换进度。
4. **动态 query 的隔离未完成。** 当前 mask 将补齐 query 的行到有效 query 的列设为 True，有效 query 仍能读取补齐 query；批量动态分支重新生成 mask 时也没有保留原去噪 mask。匹配器给补齐行设置大代价，但 VFL 仍计算所有 query，OBB 后处理没有按 `num_queries_list` 排除补齐输出。不能写成完整屏蔽补齐 query 或严格隔离去噪组。
5. **Query 数量未按候选 token 数截断。** 当前仅使用配置上下限；小输入下可能请求超过候选数量的 TopK。动态数量与固定 `tgt_embed` 的组合也未完整适配。当前 s 配置使用默认 `learn_query_content=false`。
6. **部署仍保留动态 query。** 当前 `convert_to_deploy` 只启用密度排序等已有部署处理，没有落实固定 query 的导出策略。
7. **实现规模与组合范围有限。** 旋转目标图在 CPU NumPy 中逐目标遍历全图，开销随目标数和图像面积增长。当前仅新增 s 模型 YAML，未扩展 n/m 配置或 RT-DETRv3 多组监督组合。

## 7. 论文方法描述参考

### 中文草稿

我们将基于密度的查询选择框架扩展至旋转目标检测。为将目标方向和形状纳入空间监督，对每个目标构造以其中心为均值、以宽高确定主轴尺度的旋转椭圆高斯，并通过旋转矩阵将标注角度编码到协方差中。各目标的高斯在有限图像网格内分别归一化后叠加，使目标密度图的离散积分对应目标数量。模型沿用轻量密度生成和多尺度门控特征增强组件，并将其连接至五维旋转框解码器。解码器保留四边分布细化，使用独立角度预测头更新方向，同时采用已有旋转几何匹配与损失进行监督。空间密度损失与计数损失联合约束密度分支，预测密度用于确定查询数量，并在预热后调制候选分类 logit 的排序。

### English Draft

We extend density-aware query selection to oriented object detection by introducing orientation-aware elliptical Gaussian supervision. Each object defines a Gaussian centered at its annotated location, with principal-axis scales derived from its width and height. The annotated orientation rotates the covariance matrix. We normalize each Gaussian over the finite image grid before aggregation, so that the discrete integral of the target density map corresponds to the object count. The model reuses the lightweight density generation and multi-scale gated feature enhancement components and connects them to a five-dimensional oriented-box decoder. The decoder retains distribution refinement for the four box sides and uses a separate angle head for orientation updates, together with the existing oriented matching and loss functions. Spatial density and count losses supervise the density branch; its predictions determine the query budget and modulate proposal classification logits after a warmup period.

这些段落可以作为方法介绍的起点。完整损失公式应使用第 5 节的实际实现；不能据此增加已经解决动态 query 隔离、端到端旋转等变性或精度提升的表述。

## 8. 训练时间记录

为估计 DQS 分支的训练开销，使用相同的 UAV-ROD 数据、`640×640` 输入、训练 batch 8、8 个 worker、FP32、相同骨干预训练权重和随机种子进行对照。普通 OBB 使用 `OBBDFINETransformer`，DQS-OBB 使用 `DQSOBBDFINETransformer`，两者的训练 dataloader 和 criterion 设置保持一致；DQS-OBB 额外启用密度图与密度计数损失。DQS-OBB 的密度排序在第 10 个 epoch 首个 batch 开启，普通 OBB 没有该分支。

| 模型 | epoch 数 | 每 epoch batch 数 | 纯训练总耗时 | 纯训练平均耗时/epoch | 完整 fit 耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DQS-OBB | 20 | 143 | 1657 s | 82.85 s | 29:51 |
| OBB baseline | 2 | 143 | 59 s | 29.50 s | 1:10 |

纯训练耗时来自训练循环输出的 `Epoch: ... Total time`；完整 fit 耗时还包括每轮验证、保存和日志操作。因此，当前实现中 DQS-OBB 的单 epoch 训练时间约为普通 OBB 的 `2.81×`。这个比值只反映本次配置和硬件上的端到端训练循环，不等同于单独密度模块的理论 FLOPs 比值。DQS-OBB 的时间日志位于 `outputs_tests/dfine_s_dqs_obb_20_epoch102/train.log`，普通 OBB 的临时基线日志位于 `/tmp/dfine-obb-baseline-2-timing.log`。

工程上可以考虑延后启用 DQS 改进：前期先使用普通 `OBBDFINETransformer` 训练主干和 OBB 检测头，待基础定位与角度回归基本收敛后，再切换到 `DQSOBBDFINETransformer`，开启密度特征增强、密度损失和密度排序。这样可以避免在训练早期持续承担约 `2.81×` 的单 epoch 开销。该策略需要单独微调切换 epoch、学习率和密度损失权重，并与从头启用 DQS 的方案对照；在没有对照实验前，不能假设后置启用不会损失最终精度。
