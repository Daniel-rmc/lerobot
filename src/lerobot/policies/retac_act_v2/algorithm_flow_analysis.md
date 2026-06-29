# ReTac-ACT 算法流程分析

本文档梳理修改后的 `ReTac-ACT` 在推理和训练时的数据流与算法流程，重点说明：

- 输入数据如何进入模型
- 视觉与触觉特征如何编码
- `alpha`、`visual_reliability`、`tactile_reliability` 如何参与融合
- 动作是如何生成的
- 训练时各项损失如何作用到不同模块

相关实现文件：

- `code/policies/retac_act_v2/modeling_retac_act_v2.py`
- `code/policies/retac_act_v2/configuration_retac_act_v2.py`
- `code/policies/act/processor_act.py`
- `code/policies/utils.py`

---

## 1. 总体结构

当前版本的 ReTac-ACT 可以拆成 5 个连续模块：

1. 输入预处理
2. 视觉编码与触觉编码
3. 可靠性感知的动态融合
4. ACT编码器与解码器
5. 动作输出与训练损失

从功能上看，它是在标准ACT上加入了三条增强路径：

- 视觉/触觉的真正模态级动态融合
- 触觉重建辅助任务
- 融合诊断与训练/推理期 trace 记录

---

## 2. 输入与配置约束

### 2.1 输入模态

ReTac-ACT 默认要求以下输入：

- 多路视觉图像 `visual_cameras`
- 至少一路触觉图像 `tactile_cameras`
- 机器人状态 `observation.state`

其中：

- `visual_cameras` 是视觉相机列表
- `tactile_cameras` 是触觉相机列表
- 当前代码兼容单触觉，也支持未来扩展到多触觉共享编码器

### 2.2 配置中的关键项

关键配置定义在 `configuration_retac_act_v2.py` 中：

- `adaptive_fusion=True`
- `use_modality_reliability=True`
- `use_vae=True`
- `kl_weight=10.0`
- `contrastive_weight=0.1`
- `reconstruction_weight=0.5`
- `sparsity_weight=0.0`

这意味着当前默认训练目标中：

- 开启自适应融合
- 开启可靠性感知 gate
- 开启 VAE latent 建模
- `alpha` 稀疏先验默认关闭，不人为鼓励它靠近 `0` 或 `1`

---

## 3. 推理流程

本节描述从机器人实时观测到最终输出动作的全过程。

### 3.1 原始观测到模型输入

如果走标准推理工具链，原始观测会先经过：

1. 取出配置中定义的特征键
2. 图像从 `HWC uint8` 转成 `CHW float`
3. 图像数值缩放到 `[0, 1]`
4. 为每个输入添加 batch 维
5. 移动到模型设备
6. 根据数据集统计量做归一化

因此进入策略模型前，输入张量已经是标准化后的 batch tensor。

### 3.2 推理入口

推理主入口是 `ReTacACTPolicy.select_action()`。

它有两种工作模式：

- 如果开启 `temporal_ensemble_coeff`，每一步都重新预测一个 action chunk，再通过时间集成得到当前动作
- 如果没有开启 temporal ensemble，则当动作队列为空时预测一个 chunk，并缓存前 `n_action_steps` 个动作，之后逐步弹出

因此策略并不是每一步都完整运行一次 decoder。在默认 chunked action 模式下，它会按块预测、按步消费。

### 3.3 组装图像输入

进入 `predict_action_chunk()` 后，代码会：

1. 从 batch 中按 `visual_cameras` 取出所有视觉图像
2. 从 batch 中按 `tactile_cameras` 取出所有触觉图像
3. 将它们汇总到 `OBS_IMAGES`
4. 调用 `self.model(batch)`

这一步本身不做编码，只是把多路视觉/触觉输入显式整理出来。

### 3.4 推理时 latent 的处理

进入 `ReTacACT.forward()` 后，首先会判断是否需要使用 VAE encoder。

推理时由于没有监督动作 `ACTION`，所以不会构造 VAE 后验分布，逻辑会直接走到：

- `mu = None`
- `log_sigma_x2 = None`
- `latent_sample = 0`

也就是说，推理时 encoder 的 latent token 是一个固定零向量经过线性映射后的结果。

这点很重要：

- 训练时 latent 是由 `state + action` 编出来的
- 推理时 latent 是固定零向量

因此推理阶段的行为主要依赖视觉、触觉和状态主干，而不是依赖一个随机采样 latent。

### 3.5 视觉编码

视觉编码流程如下：

1. 每路视觉图像进入 ResNet backbone
2. 取 `layer4` 输出作为 `feature_map`
3. 用 `1x1 conv` 将通道投影到 `dim_model`
4. 用二维正弦位置编码生成视觉 token 的空间位置编码
5. 将每个 feature map 展平成 token 序列

结果是每个视觉相机都得到一组形状近似为：

- `visual_tokens_i: (B, N_visual_i, D)`

这些 token 会先保留按相机分组的结构，再在融合模块里合并。

### 3.6 触觉编码

触觉编码使用共享的 `TactileEncoder`：

1. 触觉图像进入多层 CNN encoder
2. 输出特征图经过 `AdaptiveAvgPool2d((14, 14))`
3. 再通过投影层映射到 `tactile_feature_dim`
4. 再用 `1x1 conv` 投影到 `dim_model`
5. 最后展平成 tactile token

因此每个触觉流输出：

- `tactile_tokens_i: (B, N_tactile_i, D)`

当前设计支持多触觉共享同一个触觉编码器，这样未来扩展多 tactile stream 时不需要复制整套 backbone。

### 3.7 可靠性感知的动态融合

这是当前 ReTac-ACT 与普通 ACT 的核心区别。

融合模块 `TrueModalityFusionModule` 接收三类输入：

- 按相机分组的视觉 token
- 按传感器分组的触觉 token
- 当前机器人状态 `robot_state`

融合过程分 4 步。

#### 第一步：构建模态摘要与质量统计

对于视觉和触觉两个模态，模块分别计算：

- token 全局均值摘要
- token 的空间离散度
- 多流之间的一致性标准差
- token 能量均值
- 归一化熵
- 峰值与均值的比值

这些统计量的目标不是手工定义“遮挡程度”或“触觉有效性”的绝对物理量，而是提供一组可学习的代理描述符，让 gate 去学习：

- 当前视觉是否退化
- 当前触觉是否更有判别性

#### 第二步：预测视觉/触觉可靠性

如果 `use_modality_reliability=True`，则：

- `visual_global + visual_quality_stats -> visual_reliability_head`
- `tactile_global + tactile_quality_stats -> tactile_reliability_head`

得到：

- `visual_reliability_logit`
- `tactile_reliability_logit`

然后通过 `sigmoid` 转成：

- `visual_reliability`
- `tactile_reliability`

它们本质上是 learned reliability score，不是人工硬阈值。

#### 第三步：预测融合权重 alpha

gate network 的输入由以下部分拼接而成：

- `robot_state`
- `visual_global`
- `tactile_global`
- `visual_quality_stats`
- `tactile_quality_stats`
- `visual_reliability`
- `tactile_reliability`

随后得到 `alpha_logit`。

另外代码显式加入了一项：

- `alpha_logit += tactile_reliability_logit - visual_reliability_logit`

这使得当触觉可靠性更高时，`alpha` 更容易增大；当视觉可靠性更高时，`alpha` 更容易减小。

最后经过带温度的 sigmoid：

- `alpha = sigmoid(alpha_logit / temperature)`

因此：

- `alpha` 趋近 `0` 时，更偏向视觉
- `alpha` 趋近 `1` 时，更偏向触觉

#### 第四步：双向交叉注意力与真正融合

融合不是简单线性加权原始特征，而是先做双向交叉注意力：

- `tactile_attended = tactile query <- visual key/value`
- `visual_attended = visual query <- tactile key/value`

然后再做模态级加权：

- `fused_visual = (1 - alpha) * visual_tokens + alpha * visual_attended`
- `fused_tactile = alpha * tactile_tokens + (1 - alpha) * tactile_attended`

最后拼接成：

- `fused_tokens = [fused_visual; fused_tactile]`

关键改动在于：这些 `fused_tokens` 现在真正进入了 ACT encoder，而不是像之前那样算完不使用。

### 3.8 ACT 编码器与解码器

融合后，encoder 输入由三部分组成：

1. `latent token`
2. `robot state token`
3. `fused visual+tactile tokens`

然后：

- 所有 token 加上各自位置编码
- 送入 ACT encoder
- decoder 端使用长度为 `chunk_size` 的 learned query token
- decoder 输出经过 `action_head`

最终得到：

- `actions: (B, chunk_size, action_dim)`

### 3.9 推理输出

`select_action()` 不会直接把整个 `chunk` 全部发给机器人，而是：

- temporal ensemble 模式下输出当前融合后的单步动作
- 非 temporal ensemble 模式下从缓存队列中取当前一步动作

如果走 post-processor，还会做动作反归一化，最终再映射成具名 action dict。

### 3.10 推理时的监控量

推理时虽然不算训练损失，但仍会记录：

- `FusionAlpha`
- `VisualReliability`
- `TactileReliability`
- `ReliabilityGap`
- `AlphaVariance`
- `Temperature`

这些指标可以通过 `enable_fusion_trace()` 导出到 CSV，并配合 `plot_fusion_dynamics.py` 做曲线分析。

---

## 4. 训练流程

训练流程和推理主干相同，但多了：

- VAE 后验编码
- 行为克隆损失
- KL 损失
- 对比损失
- 触觉重建损失
- 训练 trace 记录

### 4.1 训练入口

训练调用 `ReTacACTPolicy.forward(batch)`。

流程上先与推理一致：

1. 整理视觉与触觉图像到 `OBS_IMAGES`
2. 调用 `self.model(batch)`
3. 获得 `actions_hat`、latent 参数、辅助损失

### 4.2 数据一致性检查

训练阶段第一次 forward 时，会运行 `_check_data_consistency()`。

它会检查：

- 每路视觉图像是否存在
- 每路视觉图像尺寸是否为 `(3, 480, 640)`
- 每路触觉图像是否存在
- 每路触觉图像尺寸是否为 `(3, 480, 640)`
- 触觉图像是否异常地和视觉图像几乎完全一致
- `observation.state` 是否存在

这一步不参与优化，但非常有助于排查数据管道错误。

### 4.3 训练时的 VAE latent

训练时如果满足：

- `use_vae=True`
- batch 中包含 `ACTION`
- 当前处于 `self.training`

则会启用 VAE encoder。

构造方式是：

1. 一个 `cls token`
2. `robot_state` 经过线性映射
3. ground-truth `action chunk` 经过线性映射
4. 三者拼接后送进 VAE encoder

输出 `cls_token_out` 再经过线性层，得到：

- `mu`
- `log_sigma_x2`

随后通过重参数化得到：

- `latent_sample = mu + exp(log_sigma_x2 / 2) * epsilon`

这个 latent sample 会作为主 encoder 的第一个 token 输入。

训练时这样做的目的，是让模型学习一个动作条件下的后验潜空间，从而让动作预测更具多模态表达能力。

### 4.4 主干前向与推理相同

除 latent 这一步外，后续主干与推理阶段是一致的：

1. 视觉编码
2. 触觉编码
3. 可靠性估计
4. `alpha` 计算
5. 双向交叉注意力
6. 模态级动态融合
7. ACT encoder
8. ACT decoder
9. action chunk 预测

因此训练时动作损失会直接回传到：

- decoder / encoder
- 视觉 backbone
- tactile encoder
- fusion module
- gate network
- reliability heads

这也是当前修改后最关键的正确性保证。

### 4.5 主损失：L1 行为克隆损失

训练主损失是 action prediction 的 `L1 loss`：

- 预测动作 `actions_hat`
- 对比 ground-truth `batch[ACTION]`
- 对 padding 的 action 位用 `action_is_pad` 做 mask

因此主目标仍然是行为克隆。

### 4.6 VAE 的 KLD 损失

如果训练时得到了 `mu` 和 `log_sigma_x2`，则会计算：

- `kld_loss = D_KL(q(z|x,a) || N(0, I))`

并加入总损失：

- `loss = l1_loss + kl_weight * kld_loss`

这项损失的作用是约束 latent space 不要过度发散，让训练时得到的后验分布更接近标准正态。

### 4.7 对比损失

融合模块内会计算视觉和触觉之间的 InfoNCE 对比损失：

1. 对视觉 token 平均池化，得到视觉全局向量
2. 对触觉 token 平均池化，得到触觉全局向量
3. 通过投影头映射到对比学习空间
4. 计算 batch 内相似度矩阵
5. 用对角线配对作为正样本

这样做的目的是让视觉和触觉的高层语义更一致，从而提升融合前的跨模态对齐质量。

### 4.8 触觉重建损失

训练时 `TactileEncoder` 会同时输出：

- tactile feature map
- tactile reconstruction

重建损失计算方式是：

1. 将原始 tactile 图像插值到 reconstruction 的尺寸
2. 与 reconstruction 做 MSE
3. 多触觉流时取平均

它的作用是：

- 防止触觉表征塌缩
- 给触觉编码器提供更直接的训练信号
- 在训练初期触觉尚未被主任务充分利用时，仍能稳定学习 tactile representation

### 4.9 Alpha 相关辅助量

训练时融合模块还会产生以下与 `alpha` 相关的量：

- `alpha_variance`
- `alpha_sparsity`

其中：

- `alpha_variance` 目前只监控，不进总损失
- `alpha_sparsity` 当前采用 Bernoulli 熵形式

但由于默认：

- `sparsity_weight = 0.0`

所以当前训练中它只记录，不会真正对优化产生影响。

这意味着现在的 `alpha` 主要由任务损失和可靠性驱动学习，而不是被手工先验强行推向 `0` 或 `1`。

### 4.10 总损失组成

当前默认总损失可以写成：

```text
total_loss
= l1_loss
+ kl_weight * kld_loss
+ contrastive_weight * contrastive_loss
+ reconstruction_weight * tactile_recon_loss
+ sparsity_weight * alpha_sparsity
```

按默认配置展开后近似为：

```text
total_loss
= l1_loss
+ 10.0 * kld_loss
+ 0.1 * contrastive_loss
+ 0.5 * tactile_recon_loss
+ 0.0 * alpha_sparsity
```

也就是说，当前默认真正参与优化的项是：

- `L1`
- `KLD`
- `Contrastive`
- `Tactile Reconstruction`

### 4.11 训练期诊断记录

训练时如果调用：

- `enable_training_fusion_trace()`

则每个 training step 都会自动记录：

- `TrainStep`
- `EpochIdx`
- `EpisodeIdx`
- `EpisodeStep`
- `FusionAlpha`
- `VisualReliability`
- `TactileReliability`
- `ReliabilityGap`
- `AlphaVariance`
- `Temperature`
- `L1Loss`
- `KLDLoss`
- `ContrastiveLoss`
- `TactileReconLoss`
- `AlphaSparsity`
- `AuxLoss`
- `TotalLoss`

这些量可以直接导出成 CSV，再用 `plot_fusion_dynamics.py` 做 step 曲线或 phase 曲线分析。

---

## 5. 推理与训练的核心差异

### 5.1 latent 来源不同

推理时：

- latent 是固定零向量

训练时：

- latent 来自 `state + action` 的 VAE 后验采样

这意味着训练和推理在 latent 支路上存在分布差异，但这也是 ACT/Conditional VAE 类方法的标准做法。

### 5.2 训练时有辅助监督，推理时没有

推理时只保留动作前向和融合统计记录。

训练时额外引入：

- 行为克隆监督
- KL 正则
- 视觉/触觉对齐监督
- 触觉重建监督

### 5.3 alpha 在当前版本中的学习来源

当前版本下，`alpha` 的主要学习来源是：

1. 动作主损失通过 `fused_tokens` 回传的梯度
2. 融合模块内部 gate 和 reliability heads 的可学习结构
3. 视觉/触觉表示变化所带来的间接监督

不是靠一个强制的 `alpha` 先验去控制。

---

## 6. 你当前最应该关注的观测量

为了判断动态融合是否真的学到了任务阶段切换，建议优先观察：

- `fusion_alpha`
- `visual_reliability`
- `tactile_reliability`
- `reliability_gap`
- `tactile_recon_loss`
- `contrastive_loss`
- `l1_loss`
- `success rate`

推荐分析逻辑：

1. 看 `fusion_alpha` 是否随 episode 阶段变化
2. 看 `visual_reliability` 是否在遮挡/接触前后下降
3. 看 `tactile_reliability` 是否在接触建立后上升
4. 看这些变化是否与成功率提升一致

如果 `alpha` 仍然几乎不动，优先怀疑：

- reliability 描述符仍不足以表达任务阶段
- batch 组织方式让 phase 信息被打散
- 主任务对融合变化不敏感
- VAE 或其他损失让动作主干过于平滑保守

---

## 7. 一句话总结

修改后的 ReTac-ACT 已经从“计算了 alpha，但没有真正控制动作预测”的结构，变成了：

```text
视觉/触觉输入
-> 模态编码
-> 可靠性感知 gate 预测 alpha
-> alpha 驱动的双向跨模态融合
-> ACT encoder/decoder
-> 动作 chunk 输出
```

训练时再叠加：

```text
行为克隆 + VAE KL + 跨模态对齐 + 触觉重建
```

因此现在的 `alpha`、`visual_reliability`、`tactile_reliability` 已经不再只是分析量，而是进入了真正影响动作预测的主干路径。

---

## 8. Alpha 在双向交叉注意力之后是否还有作用

这是一个非常关键的问题。客观结论是：

- `alpha` 仍然有作用
- 但它控制的不是“要不要做双向交叉注意力”
- 它控制的是“交叉注意力算完之后，保留多少原模态表征、采纳多少跨模态修正”

当前实现的核心公式是：

```text
tactile_attended = LN(Attn(tactile <- visual) + tactile_tokens)
visual_attended  = LN(Attn(visual <- tactile) + visual_tokens)

fused_visual  = (1 - alpha) * visual_tokens + alpha * visual_attended
fused_tactile = alpha * tactile_tokens + (1 - alpha) * tactile_attended
```

把它改写一下会更直观：

```text
fused_visual
= visual_tokens + alpha * (visual_attended - visual_tokens)

fused_tactile
= tactile_attended + alpha * (tactile_tokens - tactile_attended)
```

从这个形式可以直接看出：

- `alpha` 会直接改变最终送入 encoder 的 token 内容
- 它不是无效参数
- 它决定的是每个分支向“跨模态修正结果”偏移多少

### 8.1 Alpha 的直观含义

在这套实现里，`alpha` 更接近“跨模态修正采纳比例”，而不是“视觉权重 vs 触觉权重”的纯开关。

具体来说：

- 当 `alpha` 接近 `0` 时，视觉分支更保留原始视觉表征，而触觉分支更采用由视觉修正过的 `tactile_attended`
- 当 `alpha` 接近 `1` 时，触觉分支更保留原始触觉表征，而视觉分支更采用由触觉修正过的 `visual_attended`
- 当 `alpha` 在 `0.5` 附近时，两边都处于混合状态

因此它不是简单地表达：

- “现在只看视觉”
- “现在只看触觉”

而更像是在表达：

- “当前更让哪一个模态保持原貌”
- “当前更让哪一个模态多接收来自另一个模态的修正”

### 8.2 为什么说 alpha 不是纯粹的模态权重

因为双向交叉注意力总是在 `alpha` 之前先计算完成。

也就是说：

- 无论 `alpha` 取什么值，`visual_attended` 和 `tactile_attended` 都已经存在
- 所以 `alpha` 无法决定“是否发生视觉-触觉交互”
- 它只能决定“交互结果在最终融合表示里占多少比例”

这带来一个重要后果：

- 即使 `alpha = 0`，最终表示里也不等于“完全没有触觉信息”
- 即使 `alpha = 1`，最终表示里也不等于“完全没有视觉信息”

原因是：

- `tactile_attended` 本身已经包含视觉信息
- `visual_attended` 本身已经包含触觉信息

所以严格地说，这一版 `alpha` 不是“模态选择开关”，而是“跨模态更新强度控制器”。

### 8.3 极端情况分析

当 `alpha = 0` 时：

```text
fused_visual  = visual_tokens
fused_tactile = tactile_attended
```

这时：

- 视觉分支保持原始视觉
- 触觉分支使用视觉增强后的触觉表示

因此它不是“纯视觉”，而是“视觉主导 + 触觉分支被视觉校正”。

当 `alpha = 1` 时：

```text
fused_visual  = visual_attended
fused_tactile = tactile_tokens
```

这时：

- 触觉分支保持原始触觉
- 视觉分支使用触觉增强后的视觉表示

因此它也不是“纯触觉”，而是“触觉主导 + 视觉分支被触觉校正”。

当 `alpha = 0.5` 时：

```text
fused_visual  = 0.5 * visual_tokens + 0.5 * visual_attended
fused_tactile = 0.5 * tactile_tokens + 0.5 * tactile_attended
```

这时两个分支都处在中间混合状态。

### 8.4 Alpha 是否真的能显著影响结果

从数学上讲，能不能“显著影响”取决于以下差值有多大：

- `visual_attended - visual_tokens`
- `tactile_tokens - tactile_attended`

因为：

- 如果 `visual_attended` 和 `visual_tokens` 很接近
- 且 `tactile_attended` 和 `tactile_tokens` 也很接近

那么即使 `alpha` 在变，最终 `fused_tokens` 的变化也会很小。

这意味着：

- `alpha` 是否有力，不只取决于 `alpha` 自己是否变化
- 还取决于双向交叉注意力到底产生了多大的跨模态修正

换句话说，如果 cross-attention 学得很弱，`alpha` 即使数值在变，行为上也可能看起来“作用不明显”。

### 8.5 当前实现的优点

这套设计的优点是：

- 保留了两个模态分支，不会粗暴丢弃任何一个模态
- 允许视觉和触觉互相修正
- `alpha` 直接进入最终 encoder 输入，因此它确实能够影响动作预测

相比之前“算了 `alpha` 但没进主干”的版本，现在它已经是真正有效的控制量。

### 8.6 当前实现的局限

这套设计的局限也很明确：

- `alpha` 的物理语义不够纯
- 它不能严格表示“视觉占 80%，触觉占 20%”
- 它更像是“跨模态修正比例”，而不是“模态权重”

所以如果你希望 `alpha` 成为一个非常可解释的“任务阶段门控系数”，例如：

- 接近阶段主要依赖视觉
- 接触阶段主要依赖触觉

那当前实现虽然比旧版合理很多，但还不是最纯粹的设计。

### 8.7 客观总结

对这个问题最准确的总结是：

- `alpha` 在当前实现里 definitely 还有作用
- 它直接决定最终送入 ACT encoder 的融合 token 内容
- 但它控制的是跨模态修正的采纳比例，而不是是否做交叉注意力
- 因此它不是严格意义上的“视觉/触觉硬权重”
- 如果 cross-attention 产生的修正幅度本来就很小，那么 `alpha` 的变化也可能难以在行为上放大出来
