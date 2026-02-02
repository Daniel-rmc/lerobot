# Resume训练指南 - ACT Visuotactile

## 概述

当训练中断或想要继续训练时，可以使用resume功能从checkpoint恢复。

## 使用方法

### 1. 找到checkpoint路径

训练过程中，模型会定期保存到checkpoints目录：

```bash
# 查看最近的训练输出
ls -lht /workspace/lerobot/outputs/merged/

# 示例输出
drwxr-xr-x IROS_act_visuotactile_merged_200_next_fps10_20260202_161704/
```

每个训练目录包含：
```
IROS_act_visuotactile_merged_200_next_fps10_20260202_161704/
├── checkpoints/
│   ├── last/
│   │   └── pretrained_model/
│   │       ├── train_config.json      ← 需要这个文件
│   │       ├── model.safetensors
│   │       └── config.json
│   └── 013680/  (每save_freq步保存一次)
│       └── pretrained_model/
│           └── train_config.json
└── pretrained_model/  (最终模型)
```

### 2. Resume训练命令

#### V1 Resume

```bash
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_num=1 \
  --resume \
  --config_path=/workspace/lerobot/outputs/merged/IROS_act_visuotactile_merged_200_next_fps10_20260202_161704/checkpoints/last/pretrained_model/train_config.json
```

#### V2 Resume

```bash
bash lerobot/scripts_rmc/train_act_visuotactile_v2.sh \
  --gpu_num=1 \
  --resume \
  --config_path=/workspace/lerobot/outputs/merged/IROS_act_visuotactile_v2_merged_200_next_fps10_YYYYMMDD_HHMMSS/checkpoints/last/pretrained_model/train_config.json
```

#### 指定GPU Resume

```bash
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_id=0 \
  --resume \
  --config_path=/path/to/train_config.json
```

### 3. Resume vs 新训练的区别

| 参数 | 新训练 | Resume |
|------|--------|--------|
| 模型权重 | 随机初始化 | 从checkpoint加载 |
| 优化器状态 | 新建 | 从checkpoint恢复 |
| 训练步数 | 从0开始 | 从保存的step继续 |
| W&B run | 新run | 继续原run或新run |
| 学习率 | 初始值 | 从保存的lr继续 |

## 常见场景

### 场景1：训练中断后恢复

```bash
# 1. 查找最近的checkpoint
LAST_TRAINING=$(ls -td /workspace/lerobot/outputs/merged/IROS_act_visuotactile* | head -1)
echo "最近训练: $LAST_TRAINING"

# 2. Resume
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_num=1 \
  --resume \
  --config_path=$LAST_TRAINING/checkpoints/last/pretrained_model/train_config.json
```

### 场景2：从特定checkpoint继续训练

```bash
# 从第13680步的checkpoint继续
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_num=1 \
  --resume \
  --config_path=/workspace/lerobot/outputs/merged/IROS_act_visuotactile_merged_200_next_fps10_20260202_161704/checkpoints/013680/pretrained_model/train_config.json
```

### 场景3：换GPU继续训练

```bash
# 原来在GPU 0训练，现在换到GPU 1
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_id=1 \
  --resume \
  --config_path=/path/to/train_config.json
```

### 场景4：多GPU恢复

```bash
# 原来单GPU，现在用2个GPU
bash lerobot/scripts_rmc/train_act_visuotactile.sh \
  --gpu_num=2 \
  --resume \
  --config_path=/path/to/train_config.json
```

## Resume检查清单

Resume之前确认：

- [ ] checkpoint文件存在：`train_config.json`, `model.safetensors`, `config.json`
- [ ] 有足够磁盘空间（新输出目录）
- [ ] GPU显存充足
- [ ] W&B可访问（如果需要）

## 注意事项

### ✅ 会保留的内容

- 模型权重
- 优化器状态（momentum等）
- 训练步数计数器
- 所有超参数（从train_config.json读取）

### ⚠️ 会改变的内容

- 输出目录（会创建新的带时间戳的目录）
- W&B run id（默认创建新run，除非明确指定）
- 日志文件

### ❌ 不会改变的内容

- 数据集路径（使用checkpoint中保存的路径）
- 模型架构（使用checkpoint中的配置）
- Batch size, learning rate等超参（除非手动覆盖）

## 故障排除

### 问题1：找不到checkpoint

```bash
# 检查checkpoint是否存在
ls -lh /path/to/checkpoints/last/pretrained_model/

# 应该看到
train_config.json
model.safetensors
config.json
```

### 问题2：GPU内存不足

Resume时可能需要更多显存（因为优化器状态）

```bash
# 解决方案：降低batch size
# 在脚本开头添加
export BATCH_SIZE=16
bash lerobot/scripts_rmc/train_act_visuotactile.sh --resume --config_path=...
```

### 问题3：Config不匹配

如果修改了模型架构，无法resume：

```bash
# 错误示例
# 原训练: chunk_size=50
# Resume时改为: chunk_size=100  ← 会报错

# 解决：使用相同的配置，或从头训练
```

### 问题4：W&B连接问题

```bash
# 如果W&B无法连接，使用离线模式
export WANDB_MODE=offline
bash lerobot/scripts_rmc/train_act_visuotactile.sh --resume --config_path=...

# 训练完成后手动同步
wandb sync /workspace/lerobot/outputs/*/wandb/
```

## 快速Resume命令生成器

```bash
# 自动生成resume命令
cat > quick_resume.sh << 'EOF'
#!/bin/bash
LAST_DIR=$(ls -td /workspace/lerobot/outputs/merged/IROS_act_visuotactile_merged* 2>/dev/null | head -1)

if [ -z "$LAST_DIR" ]; then
  echo "❌ 未找到训练目录"
  exit 1
fi

CONFIG_PATH="$LAST_DIR/checkpoints/last/pretrained_model/train_config.json"

if [ ! -f "$CONFIG_PATH" ]; then
  echo "❌ 未找到checkpoint: $CONFIG_PATH"
  exit 1
fi

echo "🔄 准备Resume训练"
echo "📁 Checkpoint: $CONFIG_PATH"
echo ""
echo "执行命令:"
echo "bash lerobot/scripts_rmc/train_act_visuotactile.sh --gpu_num=1 --resume --config_path=\"$CONFIG_PATH\""
echo ""
read -p "确认执行? [y/N] " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
  bash lerobot/scripts_rmc/train_act_visuotactile.sh --gpu_num=1 --resume --config_path="$CONFIG_PATH"
fi
EOF

chmod +x quick_resume.sh

# 使用
./quick_resume.sh
```

## Resume最佳实践

1. **定期保存checkpoint**：
   - 默认每20 epochs保存（`save_freq=13680`）
   - 可以降低保存频率节省磁盘空间

2. **监控训练状态**：
   - Resume前检查W&B，确认从哪个step继续
   - 查看loss曲线，选择合适的checkpoint

3. **备份重要checkpoint**：
   ```bash
   # 备份best checkpoint
   cp -r outputs/merged/IROS_act_visuotactile_*/checkpoints/last \
        /backup/checkpoints/visuotactile_$(date +%Y%m%d)
   ```

4. **测试resume**：
   - 先用小数据集测试resume是否正常
   - 确认loss从正确的值继续下降

祝训练顺利！🚀
