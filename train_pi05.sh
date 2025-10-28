#!/bin/bash
set -e  # 出错即退出
set -u  # 使用未定义变量时报错

#############################
# 🧩 基础配置
#############################
RUN_NAME="pi05_training"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="./outputs/${RUN_NAME}_${TIMESTAMP}"

echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "=============================================="
echo

#############################
# ⚙️ 训练参数
#############################
NUM_PROCESSES=1
ACCELERATE_PRECISION="bf16"  # accelerate 支持的 bf16
POLICY_DTYPE="bfloat16"      # lerobot 需要的 bfloat16
PORT=29500
STEPS=10000
BATCH_SIZE=32
SCHEDULER_DECAY=3000
DEVICE="cuda"

#############################
# 🧠 训练启动
#############################
accelerate launch \
    --num_processes "$NUM_PROCESSES" \
    --mixed_precision "$ACCELERATE_PRECISION" \
    --main_process_port "$PORT" \
    src/lerobot/scripts/lerobot_train.py \
        --dataset.repo_id="lerobot/svla_so101_pickplace" \
        --dataset.root="/data/svla_so100_pickplace" \
        --policy.type="pi05" \
        --output_dir="$OUTPUT_DIR" \
        --job_name="${RUN_NAME}_${TIMESTAMP}" \
        --policy.repo_id="rmc_pi05" \
        --policy.push_to_hub=false \
        --policy.pretrained_path="lerobot/pi05_libero_base" \
        --policy.compile_model=true \
        --policy.gradient_checkpointing=true \
        --wandb.enable=true \
        --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
        --policy.dtype="$POLICY_DTYPE" \
        --steps="$STEPS" \
        --eval_freq=1000 \
        --policy.scheduler_decay_steps="$SCHEDULER_DECAY" \
        --policy.device="$DEVICE" \
        --batch_size="$BATCH_SIZE" \
        --policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}' \
        --dataset.video_backend=pyav \

#############################
# ✅ 结束提示
#############################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 结果保存目录: $OUTPUT_DIR"
echo "🔎 如启用 WandB，可在仪表板上查看阶段验证曲线"
echo "=============================================="