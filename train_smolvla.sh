#!/bin/bash  
set -e  
set -u  

########################################  
# ⚙️ 检查空闲 GPU（自动选择）  
########################################  
echo "🔍 正在检测最空闲的 GPU ..."  
if ! command -v nvidia-smi &>/dev/null; then  
    echo "❌ 未检测到 nvidia-smi，请确认已安装 CUDA 驱动。"  
    exit 1  
fi  

# 获取所有 GPU 的显存占用（单位 MiB），选出最小的一张  
FREE_GPU=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
            awk '{print NR-1 " " $1}' | sort -k2 -n | head -n1 | awk '{print $1}')  

if [ -z "$FREE_GPU" ]; then  
    echo "⚠️ 无法检测 GPU 使用情况，默认使用 cuda:1"  
    DEVICE="cuda:1"  
else  
    DEVICE="cuda:${FREE_GPU}"  
    echo "✅ 选择空闲 GPU: ${DEVICE}"  
    nvidia-smi --id="${FREE_GPU}"  
fi  

########################################  
# 🧩 基础配置  
########################################  
RUN_NAME="smolvla_training"  
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")  
OUTPUT_DIR="./outputs/${RUN_NAME}_${TIMESTAMP}"  

echo "=============================================="  
echo "🚀 启动训练任务: $RUN_NAME"  
echo "🕒 时间戳: $TIMESTAMP"  
echo "📁 输出目录: $OUTPUT_DIR"  
echo "🎯 使用设备: $DEVICE"  
echo "=============================================="  
echo  

########################################  
# ⚙️ 训练参数  
########################################  
NUM_PROCESSES=1           # 默认单 GPU 安全训练（如要多 GPU 可改）  
MIXED_PRECISION="bf16"    # accelerate 精度选项: no/fp16/bf16/fp8  
PORT=29501  
STEPS=20000  
BATCH_SIZE=64  

########################################  
# 🔄 自动检测 checkpoint  
########################################  
LATEST_CKPT=$(ls -td ./outputs/${RUN_NAME}_*/checkpoints/* 2>/dev/null | head -1 || true)  
if [ -n "$LATEST_CKPT" ]; then  
    echo "🔄 检测到上次 checkpoint: $LATEST_CKPT"  
    RESUME_ARG="--resume=$LATEST_CKPT"  
else  
    echo "✨ 未检测到旧 checkpoint，从头训练"  
    RESUME_ARG="--resume=False"  
fi  

########################################  
# 🚀 启动训练  
########################################  
export NCCL_DEBUG=INFO  
export NCCL_IB_DISABLE=1  
export NCCL_P2P_DISABLE=1  
export CUDA_LAUNCH_BLOCKING=1  

accelerate launch \
    --num_processes "$NUM_PROCESSES" \
    --mixed_precision "$MIXED_PRECISION" \
    --main_process_port "$PORT" \
    src/lerobot/scripts/lerobot_train.py \
        --policy.path="lerobot/smolvla_base" \
        --policy.repo_id="local/smolvla_training" \
        --policy.push_to_hub=false \
        --dataset.repo_id="lerobot/svla_so101_pickplace" \
        --output_dir="$OUTPUT_DIR" \
        --job_name="${RUN_NAME}_${TIMESTAMP}" \
        --batch_size="$BATCH_SIZE" \
        --steps="$STEPS" \
        --policy.device="$DEVICE" \
        --wandb.enable=true \
        --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
        --rename_map='{"observation.images.up": "observation.images.camera1","observation.images.side": "observation.images.camera2"}' \
        $RESUME_ARG

########################################  
# ✅ 结束提示  
########################################  
echo  
echo "=============================================="  
echo "✅ 训练完成！"  
echo "📂 输出保存目录: $OUTPUT_DIR"  
echo