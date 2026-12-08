# OBB-DEIM 流程与公式说明

本文档总结 `engine/obbdeim` 的整体实现流程，侧重论文方法介绍中需要说明的 decoder、标签分配和损失函数。当前实现以旋转框 `xywhr` 为统一表示：

$$
b=(c_x,c_y,w,h,a),\quad c_x,c_y,w,h,a\in[0,1],
$$

其中前四维为相对图像宽高归一化后的中心点和尺度，角度预测值 `a` 通过 `angle_factor` 映射到实际弧度：

$$
\theta = \kappa a,\quad \kappa=\texttt{angle\_factor}\;(默认 \pi).
$$

在计算旋转框几何相似度、评估和后处理时，归一化框会被转换到像素尺度：

$$
\tilde b=(Wc_x,Hc_y,Ww,Hh,\kappa a).
$$

对应实现主要位于 `engine/obbdeim/decoder.py`、`matcher.py`、`criterion.py`、`box_ops.py`、`denoising.py` 和 `postprocessor.py`。

## 1. 整体流程

OBB-DEIM 将普通检测器的水平框预测扩展为五维旋转框预测，整体训练/推理流程如下：

1. Backbone/neck 输出多尺度特征 $\{F_l\}_{l=1}^{L}$。
2. Decoder 对每个尺度特征做通道投影并展平，得到 memory：

   $$
   M=\operatorname{Concat}_l(\operatorname{Flatten}(\phi_l(F_l)))\in\mathbb{R}^{B\times \sum_l H_lW_l\times C}.
   $$

3. 在每个特征位置生成五维 OBB anchor：

   $$
   A_{l,i,j}=\left(\frac{j+0.5}{W_l},\frac{i+0.5}{H_l},g2^l,g2^l,0.5\right),
   $$

   其中 $g$ 为 `grid_size`，角度初值为 $0.5$。Anchor 被转换为 logit 形式 $\sigma^{-1}(A)$，无效 anchor 置为 `inf`。
4. Encoder head 基于 memory 预测分类分数和初始框：

   $$
   Z=\operatorname{LN}(W_mM),\quad S_{enc}=W_sZ,\quad B_{enc}=\sigma(f_b(Z)+\sigma^{-1}(A)).
   $$

5. 根据 encoder 分数选择 top-$K$ 个候选作为 decoder queries。`query_select_method` 支持：
   - `default`：按每个 query 的最大类别分数选取；
   - `one2many`：在 query-class 展平空间选取；
   - `agnostic`：使用类别无关分数选取。
6. 训练阶段可拼接 contrastive denoising queries。去噪查询由 GT 标签和 GT OBB 复制得到，并注入类别噪声、框噪声和角度噪声；真实检测 queries 不能 attend 到去噪 queries，不同去噪组之间也互相隔离。
7. Transformer decoder 逐层执行 self-attention、基于旋转参考框的 multi-scale deformable cross-attention 和 FFN，并迭代细化五维 OBB。
8. Criterion 使用 Hungarian matching 对预测和 GT 做一对一标签分配，然后对主输出、辅助层输出、encoder 输出、pre 输出以及 denoising 输出计算监督。
9. 推理阶段，`OBBPostProcessor` 将归一化 OBB 还原到原图像素尺度，按分类分数取 top queries 并过滤低分预测。

## 2. Decoder 设计

`engine/obbdeim/decoder.py` 中包含两个 OBB decoder：

- `OBBRTDETRTransformerv2`：RT-DETR 风格的五维旋转框 decoder。
- `OBBDFINETransformer`：D-FINE 风格 decoder，额外引入分布式边界回归、LQE 质量估计、pre 输出和蒸馏式辅助监督。

### 2.1 旋转参考框 deformable attention

普通 deformable attention 的采样位置围绕参考点展开。OBB-DEIM 将参考点扩展为五维旋转框 $r=(x,y,w,h,\theta)$，并用角度调制采样偏移。对第 $l$ 个特征尺度、第 $m$ 个 attention head 和第 $p$ 个采样点，采样位置可概括为：

$$
P_{lmp}=(x_l,y_l)+\Delta p_{lmp}\odot \frac{R(\theta_l)(w_l,h_l)^\top\eta}{n_l},
$$

其中 $\Delta p_{lmp}$ 为网络预测的二维偏移，$n_l$ 为该尺度采样点数量，$\eta$ 为 `offset_scale`，旋转矩阵为：

$$
R(\theta)=
\begin{bmatrix}
\cos\theta & -\sin\theta\\
\sin\theta & \cos\theta
\end{bmatrix}.
$$

注意实现中 decoder 内部存储的角度是归一化值 $a$，送入 attention 前会执行：

$$
\theta = \kappa a.
$$

因此 cross-attention 实际围绕旋转候选框采样多尺度特征，使 query 的特征聚合与目标方向一致。

### 2.2 RT-DETR 风格 OBB decoder

`OBBRTDETRTransformerv2` 的第 $t$ 层 decoder 以上一层参考框 $r^{t-1}$ 为条件，执行：

$$
Q^t=\operatorname{DecLayer}(Q^{t-1}, \operatorname{PE}(r^{t-1}), M),
$$

并用残差形式细化五维旋转框：

$$
\hat b^t=\sigma\left(f_b^t(Q^t)+\sigma^{-1}(\operatorname{sg}(r^{t-1}))\right),
$$

分类 logits 为：

$$
\hat s^t=f_c^t(Q^t).
$$

训练阶段保留所有层输出作为 auxiliary outputs；推理阶段只保留 `eval_idx` 指定层。每层输出均为：

$$
\hat b^t=(\hat c_x,\hat c_y,\hat w,\hat h,\hat a)\in[0,1]^5.
$$

### 2.3 D-FINE 风格 OBB decoder

`OBBDFINETransformer` 在上述 OBB attention 基础上，引入 D-FINE 的细粒度边界分布建模。其核心包括：

1. 预回归输出：

   $$
   b_{pre}=\sigma(f_{pre}(Q^1)+\sigma^{-1}(r^0)).
   $$

2. 四边距离分布预测。每个 query 预测 $4\times(\texttt{reg\_max}+1)$ 维 logits，分别对应 left/top/right/bottom 的离散距离分布：

   $$
   D^t=f_d^t(Q^t+\operatorname{sg}(Q^{t-1}))+D^{t-1}.
   $$

3. Integral 将离散分布转为连续距离：

   $$
   p_{e,k}=\operatorname{Softmax}(D^t_{e,k}),\quad
   d_e=\sum_{k=0}^{R}p_{e,k}\,\Pi_k,\quad e\in\{l,t,r,b\},
   $$

   其中 $R=\texttt{reg\_max}$，$\Pi_k$ 为 `weighting_function` 生成的投影值。
4. 由参考框和四边距离恢复水平 `xywh`：

   $$
   \hat b^t_{xywh}=\operatorname{distance2bbox}(b_{pre,xywh}, d_l,d_t,d_r,d_b).
   $$

5. 角度单独通过 angle head 残差细化：

   $$
   \hat a^t=\sigma\left(f_\theta^t(Q^t+\operatorname{sg}(Q^{t-1}))+\sigma^{-1}(\operatorname{sg}(r^{t-1}_a))\right).
   $$

6. 最终旋转框为：

   $$
   \hat b^t=(\hat b^t_{xywh},\hat a^t).
   $$

7. LQE 使用距离分布的 top-$k$ 概率统计修正分类 logits：

   $$
   \hat s^t=f_c^t(Q^t)+f_{lqe}\left(\operatorname{TopK}(\operatorname{Softmax}(D^t))\right).
   $$

D-FINE 分支训练时还输出 `pred_corners`、`ref_points`、`pre_outputs`，并把最终层的 `teacher_corners/teacher_logits/teacher_boxes` 传给浅层 auxiliary outputs，用于分布蒸馏和角度蒸馏。

## 3. 标签分配：OBB Hungarian Matching

标签分配由 `OBBHungarianMatcher` 完成。给定第 $i$ 个预测和第 $j$ 个 GT，匹配代价为：

$$
\mathcal{C}_{ij}
=\lambda_{cls}\mathcal{C}^{cls}_{ij}
+\lambda_{L1}\left\|\hat b_{i,xywh}-b_{j,xywh}\right\|_1
+\lambda_{p}\mathcal{C}^{prob}_{ij}.
$$

当前默认权重为：

$$
\lambda_{cls}=2,\quad \lambda_{L1}=5,\quad \lambda_p=2.
$$

### 3.1 分类代价

若使用 focal loss 风格分类代价，令 $p_{i,c}=\sigma(\hat s_{i,c})$，GT 类别为 $y_j$，则：

$$
\mathcal{C}^{cls}_{ij}
=\alpha(1-p_{i,y_j})^\gamma[-\log(p_{i,y_j})]
-(1-\alpha)p_{i,y_j}^{\gamma}[-\log(1-p_{i,y_j})].
$$

若不使用 focal loss，则：

$$
\mathcal{C}^{cls}_{ij}=-p_{i,y_j}.
$$

### 3.2 OBB 几何代价

L1 代价只作用于归一化的 $xywh$：

$$
\mathcal{C}^{L1}_{ij}=\left\|\hat b_{i,xywh}-b_{j,xywh}\right\|_1.
$$

旋转框重叠代价在像素尺度上计算 ProbIoU：

$$
\mathcal{C}^{prob}_{ij}=-\operatorname{ProbIoU}(\tilde b_i,\tilde b_j).
$$

### 3.3 最优一对一分配

对每张图像独立求解二分图最小代价匹配：

$$
\sigma^*=\arg\min_{\sigma}\sum_{j=1}^{N_{gt}}\mathcal{C}_{\sigma(j),j}.
$$

实现中使用 `scipy.optimize.linear_sum_assignment`。未匹配的 queries 作为背景/负样本参与分类损失。

## 4. ProbIoU 公式

`box_ops.py` 使用概率框形式计算旋转框相似度。对旋转框 $b=(x,y,w,h,\theta)$，构造二维高斯协方差：

$$
\Sigma=R(\theta)
\begin{bmatrix}
w^2/12 & 0\\
0 & h^2/12
\end{bmatrix}
R(\theta)^\top
=
\begin{bmatrix}
A & C\\
C & B
\end{bmatrix}.
$$

对两个旋转框 $b_1,b_2$，记：

$$
D=(A_1+A_2)(B_1+B_2)-(C_1+C_2)^2+\epsilon.
$$

Bhattacharyya 距离实现为：

$$
t_1=\frac{1}{4}\frac{(A_1+A_2)(y_1-y_2)^2+(B_1+B_2)(x_1-x_2)^2}{D},
$$

$$
t_2=\frac{1}{2}\frac{(C_1+C_2)(x_2-x_1)(y_1-y_2)}{D},
$$

$$
t_3=\frac{1}{2}\log\left(
\frac{(A_1+A_2)(B_1+B_2)-(C_1+C_2)^2}
{4\sqrt{(A_1B_1-C_1^2)(A_2B_2-C_2^2)}+\epsilon}
+\epsilon
\right),
$$

$$
D_B=t_1+t_2+t_3.
$$

Hellinger 距离和 ProbIoU 为：

$$
H=\sqrt{1-\exp(-D_B)+\epsilon},\quad
\operatorname{ProbIoU}(b_1,b_2)=1-H.
$$

因此，完全重合的旋转框 ProbIoU 接近 1，位置、尺度或角度差异越大，ProbIoU 越低。

## 5. 损失函数

`OBBDEIMCriterion` 对主输出、decoder auxiliary outputs、encoder auxiliary outputs、D-FINE pre outputs 和 denoising outputs 统一计算损失。总体形式为：

$$
\mathcal{L}
=\sum_{o\in\Omega}\left(
\lambda_{vfl}\mathcal{L}_{vfl}^{o}
+\lambda_{box}\mathcal{L}_{box}^{o}
+\lambda_{prob}\mathcal{L}_{prob}^{o}
+\lambda_{fgl}\mathcal{L}_{fgl}^{o}
+\lambda_{ddf}\mathcal{L}_{ddf}^{o}
+\lambda_{\theta ddf}\mathcal{L}_{\theta ddf}^{o}
\right),
$$

其中 $\Omega$ 包含主输出、辅助层、encoder 输出、pre 输出和 denoising 输出中实际存在的项。典型 OBB-D-FINE 配置权重为：

$$
\lambda_{vfl}=1,\quad
\lambda_{box}=5,\quad
\lambda_{prob}=2,\quad
\lambda_{fgl}=0.15,\quad
\lambda_{ddf}=1.5,\quad
\lambda_{\theta ddf}=1.5.
$$

RT-DETR OBB 配置通常只使用 `vfl` 和 `boxes`，即包含 $\mathcal{L}_{vfl}$、$\mathcal{L}_{box}$ 和 $\mathcal{L}_{prob}$。

### 5.1 Varifocal Loss

设 query $i$ 与 GT $j$ 匹配，类别为 $y_j$。质量分数 $q_i$ 由匹配预测框与 GT 的 IoU 得到，支持三种形式：

- `hbox_iou`：使用外接水平框 IoU；
- `rbox_iou`：使用旋转框 IoU；
- `prob_iou`：使用 ProbIoU。

分类监督目标为：

$$
Y_{i,c}=
\begin{cases}
q_i, & c=y_j,\ i\text{ matched},\\
0, & \text{otherwise}.
\end{cases}
$$

权重为：

$$
W_{i,c}=\alpha p_{i,c}^{\gamma}(1-\mathbb{1}_{c=y_j})+Y_{i,c},
\quad p_{i,c}=\sigma(\hat s_{i,c}).
$$

于是：

$$
\mathcal{L}_{vfl}
=\frac{N_q}{N_{gt}}\sum_i\frac{1}{C}\sum_c
W_{i,c}\operatorname{BCEWithLogits}(\hat s_{i,c},Y_{i,c}).
$$

### 5.2 OBB 回归损失

对 Hungarian 匹配到的正样本，框回归包含归一化 $xywh$ 的 L1 损失和角度周期损失：

$$
\Delta\theta_i=\kappa(\hat a_i-a_i),
$$

$$
\mathcal{L}_{box}
=\frac{1}{N_{gt}}\sum_{i\in\mathcal{M}}
\left(
\left\|\hat b_{i,xywh}-b_{i,xywh}\right\|_1
+
\frac{\left|\operatorname{atan2}(\sin(2\Delta\theta_i),\cos(2\Delta\theta_i))\right|}{\kappa}
\right).
$$

这里使用 $2\Delta\theta$ 处理旋转框的 $\pi$ 周期对称性。

旋转框重叠损失为：

$$
\mathcal{L}_{prob}
=\frac{1}{N_{gt}}\sum_{i\in\mathcal{M}}
\left(1-\operatorname{ProbIoU}(\tilde b_i,\tilde b_i^{gt})\right).
$$

### 5.3 Fine-Grained Localization Loss

D-FINE 分支对四个边界距离预测离散分布。设每条边的连续目标距离为 $d$，其左右整数 bin 为：

$$
d_l=\lfloor d\rfloor,\quad d_r=d_l+1.
$$

线性插值权重为 $w_l,w_r$，预测分布 logits 为 $z$，则单边分布损失为：

$$
\ell_{fgl}
=w_l\operatorname{CE}(z,d_l)+w_r\operatorname{CE}(z,d_r).
$$

四条边使用匹配框质量 $q_i$ 加权：

$$
\mathcal{L}_{fgl}
=\frac{1}{N_{gt}}\sum_{i\in\mathcal{M}}\sum_{e\in\{l,t,r,b\}}
q_i\left[
w_{i,e,l}\operatorname{CE}(z_{i,e},d_{i,e,l})
+w_{i,e,r}\operatorname{CE}(z_{i,e},d_{i,e,r})
\right].
$$

目标距离由 `bbox2distance(ref_points, gt_xyxy, reg_max, reg_scale, up)` 生成。

### 5.4 Decoder Distillation Focal Loss

D-FINE auxiliary outputs 会接收最终层预测作为 teacher。对于边界分布，温度为 $T$：

$$
\mathcal{L}_{ddf}
=\operatorname{Agg}\left(
\omega_i T^2
\operatorname{KL}\left(
\operatorname{Softmax}(D_i^{teacher}/T)
\;\|\;
\operatorname{Softmax}(D_i^{student}/T)
\right)
\right).
$$

其中 $\omega_i$ 是 query 权重：匹配正样本使用预测与 GT 的质量分数，未匹配 query 使用 teacher 分类置信度。`Agg` 会分别计算正负 query 的平均损失，再用正负样本数量的平方根权重合并。

角度蒸馏项为：

$$
\mathcal{L}_{\theta ddf}
=\operatorname{Agg}\left(
\omega_i
\frac{\left|\operatorname{atan2}(\sin(2\Delta\theta_i^T),\cos(2\Delta\theta_i^T))\right|}{\kappa}
\right),
$$

其中：

$$
\Delta\theta_i^T=\kappa(\hat a_i^{student}-\hat a_i^{teacher}).
$$

## 6. Denoising 训练分支

`denoising.py` 生成 contrastive denoising queries。对每张图像最多取 `max_gt_num` 个 GT，复制为 `2 * num_group` 组，其中一半为 positive denoising，一半为 negative denoising。

类别噪声：

$$
\tilde y=
\begin{cases}
\operatorname{RandClass}, & u < 0.5\rho_{label},\\
y, & \text{otherwise}.
\end{cases}
$$

框噪声先将 $xywh$ 转成 $xyxy$，按宽高的一半缩放随机扰动后再转回 $xywh$。当 `noise_mode="xyxya"` 时，还对角度加入扰动：

$$
\tilde a=(a+\epsilon_a)\bmod 1,
\quad
\epsilon_a=s\cdot u\cdot a\cdot \rho_{angle}/18,
$$

其中 $s\in\{-1,1\}$，negative denoising 使用更大的随机扰动幅度。

Denoising 分支不经过 Hungarian matching，而是通过 `dn_positive_idx` 直接与对应 GT 对齐：

$$
\mathcal{M}_{dn}=\{(\text{dn\_positive\_idx}, \text{gt\_idx})\}.
$$

其损失形式与普通 decoder 输出一致，但归一化分母乘以 `dn_num_group`。

## 7. 后处理与评估

`OBBPostProcessor` 将模型输出从归一化尺度恢复到原图尺度：

$$
(c_x,c_y,w,h,a)\rightarrow(Wc_x,Hc_y,Ww,Hh,\kappa a),
$$

若输入经过 resize-pad，则先减去 padding，再除以 resize scale。分类使用 sigmoid 时，在 query-class 展平维度取 top-$K$：

$$
(score,label,query)=\operatorname{TopK}(\sigma(\hat S)).
$$

最后按 `score_threshold` 过滤低置信度结果。`OBBEvaluator` 支持 `yolo_obb` 和 `coco_obb` 风格评估输入，内部统一使用像素尺度 `xywhr`。

## 8. 论文表述建议

论文中可将该模块概括为：在 DEIM/D-FINE 的 query-based 检测框架中，将候选框、参考点、匹配代价、回归监督和后处理全部扩展到五维 OBB 表示。Decoder 使用角度感知的 deformable attention，使采样区域随候选框方向旋转；标签分配通过分类代价、归一化框 L1 代价和像素尺度 ProbIoU 代价联合求解一对一匹配；训练损失由 VFL、周期角度回归、ProbIoU、细粒度边界分布监督和 decoder 蒸馏组成，从而同时约束类别置信度、中心尺度、旋转角度和旋转框重叠质量。
