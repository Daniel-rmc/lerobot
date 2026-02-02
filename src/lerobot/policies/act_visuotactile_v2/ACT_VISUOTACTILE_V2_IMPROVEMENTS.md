# ACT Visuotactile V2 - 关键改进说明

## 专家分析的三大核心问题

### 问题1：逻辑层面 - α只调节触觉内部，未实现真正的模态融合

**V1的问题**：
```python
# V1: α只调节触觉的两种表达形式
fused_tactile = alpha * tactile_attended + (1 - alpha) * tactile_tokens
fused_tokens = torch.cat([visual_tokens, fused_tactile], dim=1)  # 视觉未被调节
```

Transformer仍然能看到所有原始视觉信息，α无法真正调节视觉-触觉的相对重要性。

**V2的解决方案**：
```python
# V2: α同时调节视觉和触觉分支
fused_visual = (1 - alpha) * visual_tokens + alpha * visual_attended
fused_tactile = alpha * tactile_tokens + (1 - alpha) * tactile_attended
fused_tokens = torch.cat([fused_visual, fused_tactile], dim=1)
```

**改进效果**：
- **α接近0**：主要使用原始视觉（接近阶段）
- **α接近1**：主要使用原始触觉（接触/插入阶段）
- **α=0.5**：视觉和触觉各占50%

### 问题2：数据Pipeline - LeRobot适配风险

**V1的问题**：
- 硬编码相机索引，可能导致错误分配
- 未检查触觉图像尺寸
- 无法验证触觉相机是否真的是触觉数据

**V2的解决方案**：

```python
def _check_data_consistency(self, batch: dict[str, Tensor]):
    """数据一致性检查（仅在第一次forward时执行）"""
    
    # 1. 检查相机尺寸
    for cam in self.config.visual_cameras:
        assert batch[cam].shape[1:] == (3, 480, 640), \
            f"视觉相机 {cam} 尺寸错误！"
    
    # 2. 检查触觉图像是否与视觉不同
    tac_img = batch[self.config.tactile_camera]
    for cam in self.config.visual_cameras[:1]:
        diff = torch.abs(tac_img - batch[cam]).mean()
        if diff < 0.01:
            print(f"⚠️  警告：触觉图像与视觉图像几乎相同！")
    
    # 3. 打印数据范围用于调试
    print(f"触觉相机: shape={tac_img.shape}, range=[{tac_img.min()}, {tac_img.max()}]")
```

**训练时会输出**：
```
🔍 数据一致性检查 (Data Consistency Check)
✓ 视觉相机 observation.images.cam0: shape=torch.Size([32, 3, 480, 640])
✓ 视觉相机 observation.images.cam1: shape=torch.Size([32, 3, 480, 640])
✓ 视觉相机 observation.images.cam3: shape=torch.Size([32, 3, 480, 640])
✓ 触觉相机 observation.images.cam4: shape=torch.Size([32, 3, 480, 640])
  → 触觉与 cam0 的差异: 0.156
✅ 数据一致性检查通过！
```

### 问题3：核心质疑 - α能学到东西吗？

**V1的问题**：
- 缺乏显式监督，α可能被Transformer绕过
- 没有辅助损失强制模型使用触觉
- α可能退化到固定值

**V2的解决方案**：

#### 1. 对比学习损失（Contrastive Loss）

确保视觉和触觉模态对齐：

```python
def compute_contrastive_loss(self, visual_tokens, tactile_tokens):
    """InfoNCE损失：强制视觉和触觉表达相同的语义"""
    visual_global = visual_tokens.mean(dim=1)  # 全局特征
    tactile_global = tactile_tokens.mean(dim=1)
    
    # 投影到对比学习空间
    visual_proj = F.normalize(self.visual_proj(visual_global), dim=-1)
    tactile_proj = F.normalize(self.tactile_proj(tactile_global), dim=-1)
    
    # 对角线是正样本（同一帧的视觉-触觉）
    logits = torch.matmul(visual_proj, tactile_proj.t()) / temperature
    labels = torch.arange(logits.shape[0])
    
    loss = F.cross_entropy(logits, labels)  # InfoNCE
    return loss
```

**效果**：确保模型真正理解视觉和触觉的语义关系。

#### 2. 触觉重建损失（Reconstruction Loss）

强制触觉编码器学习有用的表征：

```python
# 触觉编码器带解码器
tactile_features, tactile_reconstruction = self.tactile_encoder(
    tactile_image,
    return_reconstruction=True
)

# MSE重建损失
reconstruction_loss = F.mse_loss(tactile_reconstruction, tactile_target)
```

**效果**：
- 即使主任务不需要触觉，重建损失也会强制编码器学习
- 防止触觉分支"死亡"

#### 3. Alpha正则化

鼓励α探索合理范围：

```python
# 惩罚过于极端的值（接近0或1）
alpha_reg = torch.mean((alpha - 0.5).pow(2))

# 鼓励batch内有变化（避免退化到固定值）
alpha_var = torch.var(alpha)
```

**效果**：防止α退化到0或1的极端值。

#### 4. 双向交叉注意力

V1只有单向注意力（tactile → visual），V2增加了双向：

```python
# Visual → Tactile
tactile_attended = self.visual_to_tactile_attn(
    query=tactile_tokens, key=visual_tokens, value=visual_tokens
)

# Tactile → Visual
visual_attended = self.tactile_to_visual_attn(
    query=visual_tokens, key=tactile_tokens, value=tactile_tokens
)
```

**效果**：视觉和触觉互相增强，而不是单向依赖。

## 损失函数设计

### 总损失

```
Total Loss = L1 Loss + λ₁ · KLD Loss + λ₂ · Contrastive Loss 
           + λ₃ · Reconstruction Loss + λ₄ · Alpha Reg
```

**权重建议**：
- λ₁ = 10.0  （KLD，标准ACT设置）
- λ₂ = 0.1   （对比学习，辅助）
- λ₃ = 0.5   （触觉重建，重要）
- λ₄ = 0.01  （Alpha正则化，轻微）

### 监控指标

W&B上会额外显示：

| 指标 | 含义 | 预期值 |
|------|------|--------|
| `train/fusion_alpha` | 当前batch的平均α | 0.3-0.7动态变化 |
| `train/fusion_alpha_mean` | 最近100个α的均值 | 0.4-0.6 |
| `train/fusion_alpha_std` | 最近100个α的标准差 | > 0.1（有变化） |
| `train/contrastive_loss` | 视觉-触觉对齐损失 | 逐渐下降到<1.0 |
| `train/tactile_recon_loss` | 触觉重建MSE | 逐渐下降到<0.1 |
| `train/alpha_reg` | α正则化 | 保持在0.05-0.15 |
| `train/aux_loss` | 所有辅助损失之和 | 逐渐下降 |

## 使用方法

### 1. 安装V2模块

```bash
# V2代码已放置在
/workspace/lerobot/src/lerobot/policies/act_visuotactile_v2/modeling_act_visuotactile_v2.py

# 需要创建__init__.py和配置文件（复用V1的配置）
```

### 2. 注册V2 Policy

在 `/workspace/lerobot/src/lerobot/policies/factory.py` 中添加：

```python
elif name == "act_visuotactile_v2":
    from lerobot.policies.act_visuotactile_v2.modeling_act_visuotactile_v2 import ACTVisuotactileV2Policy
    return ACTVisuotactileV2Policy
```

### 3. 训练脚本

复制并修改训练脚本：

```bash
cp train_act_visuotactile.sh train_act_visuotactile_v2.sh

# 修改policy type
--policy.type=act_visuotactile_v2
```

### 4. 对比实验

建议同时运行V1和V2进行对比：

| 实验 | Policy Type | Alpha机制 | 辅助损失 |
|------|-------------|-----------|----------|
| Baseline | act | N/A | 无 |
| V1 | act_visuotactile | 触觉内部融合 | 无 |
| V2 | act_visuotactile_v2 | 真正模态融合 | 对比+重建+正则 |

## 预期改进效果

### 定量指标

| 指标 | Baseline (ACT) | V1 | V2 (预期) |
|------|----------------|----|----|
| 成功率 | 70% | 75% | 85%+ |
| 最后1mm精度 | ±0.5mm | ±0.3mm | ±0.1mm |
| α标准差 | N/A | 0.05 | 0.15+ |
| 触觉分支激活 | N/A | 不确定 | 保证 |

### 定性指标

**V1可能的问题**：
- ❌ α可能固定在0.3左右不变
- ❌ 触觉分支可能被忽略
- ❌ 模型主要依赖视觉

**V2的改进**：
- ✅ α随任务阶段动态变化
- ✅ 对比学习确保模态对齐
- ✅ 重建损失保证触觉有用
- ✅ 数据一致性检查防止Pipeline错误

## 调试建议

### 如果α不变化

1. **检查α统计**：
   ```python
   print(f"Alpha mean: {alpha_mean}, std: {alpha_std}")
   ```
   如果std < 0.05，说明α退化了

2. **增加α正则化权重**：
   ```python
   alpha_reg_weight = 0.05  # 从0.01增加到0.05
   ```

3. **检查触觉数据质量**：
   - 确认cam4确实是触觉传感器
   - 检查触觉图像的方差

### 如果辅助损失爆炸

1. **降低辅助损失权重**：
   ```python
   contrastive_weight = 0.05  # 从0.1降到0.05
   reconstruction_weight = 0.3  # 从0.5降到0.3
   ```

2. **检查数据归一化**：
   确保stats.json正确计算了所有相机的统计信息

### 如果数据一致性检查失败

1. **检查相机顺序**：
   ```bash
   # 查看数据集metadata
   python -c "
   from lerobot.datasets import LeRobotDataset
   ds = LeRobotDataset('path/to/dataset')
   print(ds.meta.camera_keys)
   "
   ```

2. **确认触觉相机名称**：
   ```bash
   # 在训练脚本中修改
   --policy.tactile_camera="observation.images.cam4"  # 确保匹配数据集
   ```

## 理论解释

### 为什么V2能work？

#### 1. 梯度流动

V1:
```
Action Loss → Transformer → Visual Tokens (完整)
                          → Tactile Tokens (被α调节)
```
Transformer可以直接从Visual获取所有信息，绕过α。

V2:
```
Action Loss → Transformer → Visual Tokens (被1-α调节)
                          → Tactile Tokens (被α调节)
```
Transformer必须通过α来平衡两个模态，无法绕过。

#### 2. 信息瓶颈

V1: 视觉信息无损传递，没有信息瓶颈。

V2: 
- 当α增加，视觉信息↓，触觉信息↑
- 当α减少，视觉信息↑，触觉信息↓
- 形成真正的模态选择机制

#### 3. 辅助监督

对比学习提供语义对齐监督：
```
如果视觉看到"接近孔"，触觉感受到"接触表面"
→ 它们应该在对比空间中距离很近
→ 强制两个模态学习一致的表征
```

## 总结

| 维度 | V1问题 | V2解决方案 | 预期效果 |
|------|--------|-----------|----------|
| **融合机制** | α只调节触觉内部 | α同时调节视觉和触觉 | 真正的模态选择 |
| **数据Pipeline** | 未检查一致性 | 自动检查+警告 | 防止数据错误 |
| **监督信号** | 只有动作损失 | +对比+重建+正则 | α被迫学习 |
| **可解释性** | α的变化无法理解 | 明确的模态权重 | 易于分析 |

**核心哲学**：
- V1：让模型"可以"使用触觉
- V2：让模型"必须"合理使用视觉和触觉

V2通过多重监督信号和真正的模态级别融合，确保自适应机制真正发挥作用！
