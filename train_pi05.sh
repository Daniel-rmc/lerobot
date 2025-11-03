#!/bin/bash
###############################################################################
# Script Name : train_pi05.sh
# Author      : Daniel_rmc
# Created     : 2025-10-29
# Description : PI05 训练脚本（基于 Accelerate）
#                  - 参数固定为 --gpu_num=N 指定卡数
#                  - 自动检测最空闲 GPU 并分配
###############################################################################

set -e  # 出错即退出
set -u  # 使用未定义变量时报错

########################################
# ⚙️ 参数解析：只允许 --gpu_num=N
########################################
GPU_REQUESTED=1  # 默认 1 张卡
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

if [ "$VALID_ARG" = false ]; then
  echo "ℹ️ 未指定 --gpu_num 参数，默认使用 1 张 GPU 训练。"
fi

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --gpu_num 的值必须是数字，例如 --gpu_num=2"
  exit 1
fi
if [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ 参数 --gpu_num 必须大于 0"
  exit 1
fi

########################################
# ⚙️ GPU 检测与选择
########################################
echo "🔍 正在检测 GPU 状态 ..."

if ! command -v nvidia-smi &>/dev/null; then
  echo "❌ 未检测到 nvidia-smi，请确认 CUDA 驱动已安装。"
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

# 自动选显存最空闲的 N 张 GPU
FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
  awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | \
  awk '{print $1}' | tr '\n' ',' | sed 's/,$//')

export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
NUM_PROCESSES="$GPU_REQUESTED"

if [ "$NUM_PROCESSES" -eq 1 ]; then
  DEVICE="cuda:0"
  echo "🟢 单卡训练，使用 GPU ID: ${FREE_GPUS}"
else
  DEVICE="cuda"
  echo "🟢 多卡并行训练，GPU IDs: ${FREE_GPUS}"
fi

echo "📊 检测到 ${GPU_COUNT} 张 GPU，计划使用 ${NUM_PROCESSES} 张进行训练"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo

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
echo "🎯 使用设备: $DEVICE"
echo "🧠 GPU 数: $NUM_PROCESSES"
echo "=============================================="
echo

#############################
# ⚙️ 训练参数
#############################
ACCELERATE_PRECISION="bf16"  # accelerate 支持的 bf16
POLICY_DTYPE="bfloat16"      # lerobot 需要的 bfloat16
PORT=29500
STEPS=10000
BATCH_SIZE=32
SCHEDULER_DECAY=3000

#############################
# 启动训练进行检测
# 将--dataset.root路径改为待测数据集路径
#############################
accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  src/lerobot/scripts/lerobot_train.py \
      --dataset.repo_id=local/robot_manipulation_v3_xense \
      --dataset.root="/data/dataset/transform_data" \
      --policy.type="pi05" \
      --output_dir="$OUTPUT_DIR" \
      --job_name="${RUN_NAME}_${TIMESTAMP}" \
      --policy.repo_id="rmc_pi05" \
      --policy.push_to_hub=false \
      --policy.pretrained_path="model_save/pi05_libero_finetuned" \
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
      --policy.normalization_mapping='{"ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "IDENTITY"}'

#############################
# 结束提示
#############################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 结果保存目录: $OUTPUT_DIR"
echo "🔎 如启用 WandB，可在仪表板中查看训练过程"
echo "=============================================="