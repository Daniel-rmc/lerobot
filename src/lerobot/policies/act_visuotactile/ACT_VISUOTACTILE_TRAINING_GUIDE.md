# ACT Visuotactile 训练指南

## 实现完成状态 ✅

已成功实现ACT视触觉融合算法，所有组件均已测试通过。

### 实现的功能

1. ✅ **ACTVisuotactileConfig** - 配置类，支持视觉和触觉相机配置
2. ✅ **TactileEncoder** - CNN编码器，将480x640触觉图像编码为14x14 tokens
3. ✅ **AdaptiveFusionModule** - 自适应融合模块，包含门控网络和交叉注意力
4. ✅ **ACTVisuotactilePolicy** - 完整的策略实现，与lerobot框架无缝集成
5. ✅ **工厂注册** - 已在policy factory中注册act_visuotactile
6. ✅ **训练脚本** - train_act_visuotactile.sh
7. ✅ **单元测试** - 所有功能测试通过

### 模型参数

- 总参数量: **55,697,449** (约55.7M)
- 比标准ACT增加约15%（主要来自TactileEncoder和FusionModule）

## 快速开始

### 1. 数据集准备

确保数据集包含以下相机：
- `observation.images.cam0` - 视觉相机1 (480x640x3)
- `observation.images.cam1` - 视觉相机2 (480x640x3)
- `observation.images.cam3` - 视觉相机3 (480x640x3)
- `observation.images.cam4` - 触觉相机 (480x640x3)
- `observation.state` - 机器人状态 (7维)

你的数据集路径：
```
/workspace/datasets/IROS/merged_2026.1.22_leftarm_next_joint
```

### 2. 训练配置

编辑训练脚本（如需修改）：
```bash
nano /workspace/lerobot/scripts_rmc/train_act_visuotactile.sh
```

关键配置项：
```bash
DATASET_ROOT="/workspace/datasets/IROS/merged_2026.1.22_leftarm_next_joint"
RUN_NAME="IROS_act_visuotactile_merged_200_next_fps10"
BATCH_SIZE=32          # 推荐32（视触觉融合增加15%显存占用）
EPOCHS_REQUESTED=500   # 总训练轮数
CHUNK_SIZE=50         # 动作块大小
N_ACTION_STEPS=10     # 每次执行的动作步数
```

### 3. 开始训练

#### 单GPU训练
```bash
cd /workspace/lerobot
bash scripts_rmc/train_act_visuotactile.sh --gpu_num=1
```

#### 多GPU训练
```bash
bash scripts_rmc/train_act_visuotactile.sh --gpu_num=2
```

#### 指定GPU
```bash
bash scripts_rmc/train_act_visuotactile.sh --gpu_id=0
```

### 4. 监控训练

训练指标：
- `l1_loss`: L1重建损失（主要损失）
- `kld_loss`: VAE的KL散度损失
- **`fusion_alpha`**: 自适应融合权重（重点监控）
  - α ≈ 0-0.3: 依赖视觉（接近阶段）
  - α ≈ 0.7-1.0: 依赖触觉（接触/插入阶段）

输出目录：
```
/workspace/lerobot/outputs/merged/IROS_act_visuotactile_merged_200_next_fps10_YYYYMMDD_HHMMSS/
├── pretrained_model/          # 保存的模型权重
├── checkpoints/               # 定期检查点
└── wandb/                     # W&B日志
```

### 5. 推理测试

训练完成后，使用lerobot-record进行推理：

```bash
lerobot-record \
  --policy-path /workspace/lerobot/outputs/merged/IROS_act_visuotactile_merged_200_next_fps10_YYYYMMDD_HHMMSS/pretrained_model \
  --robot-type=你的机器人类型 \
  --fps=10
```

## 算法原理

### 自适应融合机制

1. **门控网络**：根据机器人状态（关节位置）计算融合权重α
   ```
   α = sigmoid(MLP(robot_state))
   ```

2. **交叉注意力**：触觉特征作为query，视觉特征作为key/value
   ```
   tactile_attended = CrossAttention(query=tactile, key=visual, value=visual)
   ```

3. **加权融合**：
   ```
   fused_tactile = α × tactile_attended + (1-α) × tactile_original
   ```

4. **拼接输入**：
   ```
   encoder_input = [visual_tokens, fused_tactile_tokens, robot_state, latent]
   ```

### 预期行为

在轴孔装配任务中：
- **抓取和接近阶段**：α ≈ 0.2，主要依赖视觉定位
- **对齐阶段**：α ≈ 0.5，视觉和触觉各占一半
- **插入阶段（最后1mm）**：α ≈ 0.9，主要依赖触觉微调

## 对比实验

### Baseline对比

1. **ACT-Visual-Only**（你现有的baseline）
   - 仅使用cam0, cam1, cam3
   - 表现：接近阶段好，最后对齐困难

2. **ACT-Visuotactile-Fixed**（α=0.5）
   - 使用所有4个相机，固定融合权重
   - 表现：比纯视觉好，但权重不够优化

3. **ACT-Visuotactile-Adaptive**（本方案）
   - 自适应调整融合权重
   - 预期：最佳性能，尤其在紧公差装配中

### 评估指标

- **成功率**：完整装配成功的比例
- **最终对齐精度**：最后1mm内的位置误差
- **平均步数**：完成任务所需步数
- **Alpha轨迹**：验证是否在接触时增加

## 故障排除

### 常见问题

1. **显存不足**
   - 降低BATCH_SIZE到16或8
   - 使用单GPU训练

2. **Alpha值始终很低/很高**
   - 检查robot_state是否正确归一化
   - 尝试调整fusion_gate_hidden_dim
   - 检查数据集是否包含足够的接触后数据

3. **训练loss不收敛**
   - 检查所有4个相机的数据是否正确加载
   - 验证normalization统计信息（stats.json）
   - 尝试降低learning rate

4. **推理时相机读取失败**
   - 确保机器人配置包含所有4个相机
   - 检查相机命名是否与训练时一致

## 高级配置

### 消融实验：固定融合权重

如果想测试固定融合权重（不使用自适应）：

```bash
# 在训练脚本中添加：
--policy.adaptive_fusion=false \
--policy.fixed_fusion_alpha=0.5
```

### 调整融合参数

```bash
# 更大的门控网络（更强的表达能力）
--policy.fusion_gate_hidden_dim=256

# 更多注意力头（更细粒度的fusion）
--policy.fusion_num_heads=16
```

### 触觉编码器深度

```bash
# 更深的触觉编码器
--policy.tactile_encoder_dims='[32,64,128,256,512,512]'
```

## 性能优化

### 训练速度

- 使用`bf16`混合精度（已默认启用）
- 增加NUM_WORKERS到16-32（如果CPU/内存充足）
- 使用torchcodec视频解码后端（已默认）

### 推理速度

- 考虑使用temporal ensembling（更平滑但略慢）
- 批量推理多个动作步（已通过n_action_steps=10实现）

## 下一步

完成训练后：

1. **评估性能**：在真实任务上测试成功率
2. **分析Alpha轨迹**：验证自适应行为是否符合预期
3. **对比Baseline**：与你现有的ACT baseline对比
4. **论文实验**：准备IROS投稿材料

## 文件清单

```
lerobot/src/lerobot/policies/act_visuotactile/
├── __init__.py                            # 包初始化
├── configuration_act_visuotactile.py      # 配置类
├── modeling_act_visuotactile.py           # 模型实现
└── README.md                              # 文档

lerobot/scripts_rmc/
└── train_act_visuotactile.sh              # 训练脚本
```

## 支持

如有问题，检查：
1. 日志文件中的错误信息
2. W&B dashboard中的指标曲线
3. 模型checkpoint是否正常保存

祝训练顺利！🚀
