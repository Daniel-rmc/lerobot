#!/bin/bash
###############################################################################  
# Script Name : train_smolvla.sh  
# Author      : Daniel_rmc  
# Created     : 2025-10-29  
# Description : 基于 Hugging Face Accelerate 的 SmolVLA 多 GPU 训练脚本  
#                  - 自动检测空闲 GPU 并分配训练  
#                  - 仅允许使用参数 --gpu_num=N 来指定 GPU 数量  
#                  - 若参数错误会友好提示  
############################################################################### 

set -e
set -u

########################################
# ⚙️ 解析命令行参数：只允许 --gpu_num=N
########################################

GPU_REQUESTED=1  # 默认使用1张卡
VALID_ARG=false

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N]"
      echo "示例: $0 --gpu_num=2"
      echo
      echo "说明:"
      echo "  --gpu_num 指定训练使用的 GPU 数量（默认 1）"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: ${arg}"
      echo "👉 正确写法示例: --gpu_num=2"
      exit 1
      ;;
  esac
done

# 若未匹配到有效参数，打印提示（可省略此段）
if [ "$VALID_ARG" = false ]; then
  echo "ℹ️ 未指定 --gpu_num 参数，默认使用 1 张 GPU 训练。"
fi

# 参数范围检查
if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 的值必须是数字，例如 --gpu_num=2"
  exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"
  exit 1
fi

########################################
# ⚙️ 检查 GPU 状态并自动选择空闲 GPU
########################################
echo "🔍 正在检测 GPU 状态 ..."

if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ 未检测到 nvidia-smi，请确认已安装 CUDA 驱动。"
    exit 1
fi

GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ "$GPU_COUNT" -eq 0 ]; then
    echo "❌ 未检测到任何 GPU。"
    exit 1
fi

if [ "$GPU_REQUESTED" -gt "$GPU_COUNT" ]; then
    echo "⚠️ 请求的 GPU 数量 ($GPU_REQUESTED) 超过可用数量 ($GPU_COUNT)，自动使用全部 $GPU_COUNT 张。"
    GPU_REQUESTED=$GPU_COUNT
fi

echo "✅ 检测到 ${GPU_COUNT} 张 GPU，可用设备如下："
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
  awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')

export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
NUM_PROCESSES="$GPU_REQUESTED"

if [ "$NUM_PROCESSES" -eq 1 ]; then
    DEVICE="cuda:0"
    echo "🟢 单卡训练，使用 GPU ID: ${FREE_GPUS}"
else
    DEVICE="cuda"
    echo "🟢 启用多卡并行训练，GPU IDs: ${FREE_GPUS}"
fi

echo "📊 检测到 ${GPU_COUNT} 张 GPU，计划使用 ${NUM_PROCESSES} 张进行训练"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo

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
echo "🧠 GPU数量: $NUM_PROCESSES"
echo "=============================================="
echo

########################################
# ⚙️ 训练参数
########################################
MIXED_PRECISION="bf16"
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
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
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
        --rename_map='{"observation.images.up":"observation.images.camera1","observation.images.side":"observation.images.camera2"}' \
        $RESUME_ARG

########################################
# ✅ 结束提示
########################################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 输出保存目录: $OUTPUT_DIR"
echo