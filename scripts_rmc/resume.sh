#!/bin/bash
###############################################################################
# Script Name : resume.sh
# Description : 从已有 checkpoint 恢复policy 训练到新输出目录
#
# 快速使用指南:
# 1. 修改下方"可调参数"部分的 RESUME_CONFIG_PATH 和 RUN_NAME
# 2. 运行命令:
#    - 在GPU 1上训练: ./resume.sh --gpu_ids=1
#    - 自动选择GPU:   ./resume.sh --gpu_num=2
#    - 查看帮助:       ./resume.sh --help
###############################################################################

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

########################################
# 🔧 可调参数 - 更换checkpoint时需要修改这里
########################################

# 1️⃣ Checkpoint配置路径（⚠️ 必改）
# 修改为你要恢复的 train_config.json 路径（注意是 train_config.json 不是 config.json）
# 路径格式: /workspace/lerobot/outputs/原训练目录/checkpoints/{last|best}/pretrained_model/train_config.json
# 
# 示例路径:
# - ACT策略:  /workspace/lerobot/outputs/IROS_act_two_task_400_next_fps10_training_20260126_211000/checkpoints/best/pretrained_model/train_config.json
# - DP策略:   /workspace/lerobot/outputs/IROS_dp_two_task_10fps_training_20260126_210744/checkpoints/last/pretrained_model/train_config.json
RESUME_CONFIG_PATH="/workspace/lerobot/outputs/IROS_dp_hexagon_200_next_fps10_20260129_165844/checkpoints/last/pretrained_model/train_config.json"

# 2️⃣ 策略运行名称（⚠️ 必改）
# 用于生成新的输出目录名和日志名称，会自动添加时间戳和"_resume"后缀
# 建议格式: 项目名_策略类型_任务描述_特征
# 
# 常见策略类型:
# - act:  ACT (Action Chunking Transformer)
# - dp:   Diffusion Policy
# - tdmpc: TD-MPC
# 
# 示例名称:
# - "IROS_act_two_task_400_next_fps10"  → 输出: IROS_act_two_task_400_next_fps10_20260127_120000_resume
# - "IROS_dp_single_task_10fps"         → 输出: IROS_dp_single_task_10fps_20260127_120000_resume
RUN_NAME="IROS_dp_hexagon_200_next_fps10"

# 3️⃣ 指定GPU（可选）
# 留空则需要通过命令行参数指定: --gpu_ids=1 或 --gpu_num=2
# 如果在此处设置，例如 DEFAULT_GPU_IDS="1"，将作为默认值
# 
# 使用场景:
# - GPU 0已占用: DEFAULT_GPU_IDS="1"
# - 使用多GPU:   DEFAULT_GPU_IDS="1,2,3"
# - 命令行指定:  DEFAULT_GPU_IDS="" (留空，然后运行时加 --gpu_ids=1)
DEFAULT_GPU_IDS=""

# 4️⃣ 训练超参数覆盖（可选）
# 如果需要在恢复训练时修改这些参数，可以在此处设置默认值
# 或通过命令行参数 --batch_size 和 --num_workers 传入
# 
# 示例:
# - 降低batch_size以节省显存: DEFAULT_BATCH_SIZE="16"
# - 增加数据加载workers:      DEFAULT_NUM_WORKERS="8"
DEFAULT_BATCH_SIZE=""
DEFAULT_NUM_WORKERS=""

########################################
# 📝 快速切换配置模板（注释掉的配置，需要时取消注释）
########################################
# 
# 🔹 ACT策略 - 双任务400步:
# RESUME_CONFIG_PATH="/workspace/lerobot/outputs/IROS_act_two_task_400_next_fps10_training_20260126_211000/checkpoints/best/pretrained_model/train_config.json"
# RUN_NAME="IROS_act_two_task_400_next_fps10"
#
# 🔹 Diffusion Policy - 双任务10fps:
# RESUME_CONFIG_PATH="/workspace/lerobot/outputs/IROS_dp_two_task_10fps_training_20260126_210744/checkpoints/last/pretrained_model/train_config.json"
# RUN_NAME="IROS_dp_two_task_10fps"
#
# 🔹 添加你的配置模板:
# RESUME_CONFIG_PATH="/workspace/lerobot/outputs/你的训练目录/checkpoints/last/pretrained_model/train_config.json"
# RUN_NAME="你的策略名称"
#

########################################
# 环境变量配置
########################################
export NCCL_DEBUG=INFO

# 【核心修复】禁用 IB 和 P2P，解决死锁问题
# 当出现多卡间通信、堵塞、某个cuda核心主进程堵塞导致死锁时使用
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

########################################
# 参数初始化（使用上方默认值）
########################################
GPU_REQUESTED=1
VALID_ARG=false
GPU_IDS="$DEFAULT_GPU_IDS"  # 使用上方设置的默认GPU IDs
OVERRIDE_BATCH_SIZE="$DEFAULT_BATCH_SIZE"
OVERRIDE_NUM_WORKERS="$DEFAULT_NUM_WORKERS"

# 解析参数，支持 "--gpu_num=2" 与 "--gpu_num 2" 两种形式；config_path 同理
while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu_num=*)
      GPU_REQUESTED="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --gpu_num)
      if [[ $# -ge 2 ]]; then
        GPU_REQUESTED="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --gpu_num 需要一个数值参数，例如 --gpu_num 2"
        exit 1
      fi
      ;;
    --gpu_ids=*)
      GPU_IDS="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --gpu_ids)
      if [[ $# -ge 2 ]]; then
        GPU_IDS="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --gpu_ids 需要GPU ID参数，例如 --gpu_ids 1 或 --gpu_ids 1,2"
        exit 1
      fi
      ;;
    --config_path=*)
      RESUME_CONFIG_PATH="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --config_path)
      if [[ $# -ge 2 ]]; then
        RESUME_CONFIG_PATH="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --config_path 需要一个路径参数，例如 --config_path /path/to/train_config.json"
        exit 1
      fi
      ;;
    --batch_size=*)
      OVERRIDE_BATCH_SIZE="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --batch_size)
      if [[ $# -ge 2 ]]; then
        OVERRIDE_BATCH_SIZE="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --batch_size 需要一个数值参数，例如 --batch_size 32"
        exit 1
      fi
      ;;
    --num_workers=*)
      OVERRIDE_NUM_WORKERS="${1#*=}"
      VALID_ARG=true
      shift
      ;;
    --num_workers)
      if [[ $# -ge 2 ]]; then
        OVERRIDE_NUM_WORKERS="$2"
        VALID_ARG=true
        shift 2
      else
        echo "❌ --num_workers 需要一个数值参数，例如 --num_workers 4"
        exit 1
      fi
      ;;
    --help|-h)
      echo "用法: $0 [选项]"
      echo "选项:"
      echo "  --gpu_num=N              自动选择N张最空闲的GPU"
      echo "  --gpu_ids=IDS            手动指定GPU IDs (例如: 1 或 1,2,3)"
      echo "  --config_path=PATH       指定checkpoint配置文件路径"
      echo "  --batch_size=N           覆盖batch size"
      echo "  --num_workers=N          覆盖num workers"
      echo ""
      echo "示例:"
      echo "  $0 --gpu_ids=1 --config_path /workspace/.../train_config.json"
      echo "  $0 --gpu_num=2 --config_path /workspace/.../train_config.json"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: $1"
      echo "使用 --help 查看帮助"
      exit 1
      ;;
  esac
done

# 参数验证：如果未指定 gpu_ids，则需要验证 gpu_num
if [ -z "$GPU_IDS" ]; then
  if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]]; then
    echo "❌ 参数 --gpu_num 必须为数字"
    exit 1
  fi
  if [ "$GPU_REQUESTED" -le 0 ]; then
    echo "❌ 参数 --gpu_num 必须大于 0"
    exit 1
  fi
fi

########################################
# 检查 GPU 并选择/验证 GPU
########################################
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "❌ 未检测到 nvidia-smi，请确认已安装 CUDA 驱动。"
  exit 1
fi

GPU_COUNT=$(nvidia-smi -L | wc -l)
if [ "$GPU_COUNT" -eq 0 ]; then
  echo "❌ 未检测到任何 GPU。"
  exit 1
fi

echo "✅ 检测到 ${GPU_COUNT} 张 GPU，可用设备如下："
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

# 如果用户手动指定了 GPU IDs，使用指定的 GPU
if [ -n "$GPU_IDS" ]; then
  echo "📌 用户手动指定 GPU IDs: $GPU_IDS"
  
  # 验证GPU IDs格式和有效性
  IFS=',' read -ra GPU_ARRAY <<< "$GPU_IDS"
  for gpu_id in "${GPU_ARRAY[@]}"; do
    if ! [[ "$gpu_id" =~ ^[0-9]+$ ]]; then
      echo "❌ GPU ID 必须是数字: $gpu_id"
      exit 1
    fi
    if [ "$gpu_id" -ge "$GPU_COUNT" ]; then
      echo "❌ GPU ID $gpu_id 不存在（可用范围: 0-$((GPU_COUNT-1))）"
      exit 1
    fi
  done
  
  # 直接使用物理GPU IDs，不做映射
  ACCELERATE_GPU_IDS="$GPU_IDS"
  NUM_PROCESSES="${#GPU_ARRAY[@]}"
  
  echo "🎯 指定使用 GPU: $ACCELERATE_GPU_IDS (共 $NUM_PROCESSES 张)"
  
else
  # 自动选择最空闲的GPU
  echo "🔍 自动选择 $GPU_REQUESTED 张最空闲的 GPU..."
  
  if [ "$GPU_REQUESTED" -gt "$GPU_COUNT" ]; then
    echo "⚠️ 请求的 GPU 数量 ($GPU_REQUESTED) 超过可用数量 ($GPU_COUNT)，自动使用全部 $GPU_COUNT 张。"
    GPU_REQUESTED=$GPU_COUNT
  fi
  
  ACCELERATE_GPU_IDS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | awk '{print $1}' | tr '\n' ',' | sed 's/,$//')
  
  NUM_PROCESSES="$GPU_REQUESTED"
  
  echo "🧠 自动选择的 GPU: $ACCELERATE_GPU_IDS"
fi

if [ "$NUM_PROCESSES" -eq 1 ]; then
  DEVICE="cuda:0"
else
  DEVICE="cuda"
fi

echo "🚀 Accelerate 将使用物理 GPU: $ACCELERATE_GPU_IDS"

echo "🔗 使用的 config_path: $RESUME_CONFIG_PATH"
if [ ! -f "$RESUME_CONFIG_PATH" ]; then
  echo "❌ 找不到 config_path 文件: $RESUME_CONFIG_PATH"
  exit 1
fi

########################################
# 输出目录 & 日志
########################################
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}_resume"
LOG_DIR="$OUTPUT_DIR/logs"
LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.txt"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "======================================"
echo "🚀 Resume训练配置"
echo "======================================"
echo "📌 策略名称: $RUN_NAME"
echo "📂 Checkpoint配置: $RESUME_CONFIG_PATH"
echo "📁 输出目录: $OUTPUT_DIR"
echo "======================================"
echo ""

ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}
PORT=${PORT:-29501}

# Collect extra args safely to avoid stray backslashes being passed to the process
EXTRA_ARGS=()
if [ -n "$OVERRIDE_BATCH_SIZE" ]; then
  EXTRA_ARGS+=("--batch_size" "$OVERRIDE_BATCH_SIZE")
fi
if [ -n "$OVERRIDE_NUM_WORKERS" ]; then
  EXTRA_ARGS+=("--num_workers" "$OVERRIDE_NUM_WORKERS")
fi

echo "🔧 resume extra args: ${EXTRA_ARGS[*]:-<none>}"
echo ""

# 根据GPU数量决定启动方式
if [ "$NUM_PROCESSES" -eq 1 ]; then
  # 单GPU：直接使用 Python 运行，确保在指定GPU上训练
  echo "🚀 启动单GPU训练 (使用 Python 直接运行)..."
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "物理GPU: $ACCELERATE_GPU_IDS"
  echo "CUDA_VISIBLE_DEVICES: $ACCELERATE_GPU_IDS"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo ""
  
  # 设置环境变量指定GPU，直接用 Python 运行
  CUDA_VISIBLE_DEVICES="$ACCELERATE_GPU_IDS" python "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="${RUN_NAME}_${TIMESTAMP}" \
    --resume=true \
    --config_path="$RESUME_CONFIG_PATH" \
    "${EXTRA_ARGS[@]}" \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
else
  # 多GPU：使用 accelerate launch
  echo "🚀 启动多GPU训练 (使用 Accelerate)..."
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo "物理GPU IDs: $ACCELERATE_GPU_IDS"
  echo "进程数量: $NUM_PROCESSES"
  echo "混合精度: $ACCELERATE_PRECISION"
  echo "端口: $PORT"
  echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
  echo ""
  
  accelerate launch \
    --num_processes "$NUM_PROCESSES" \
    --gpu_ids "$ACCELERATE_GPU_IDS" \
    --mixed_precision "$ACCELERATE_PRECISION" \
    --main_process_port "$PORT" \
    "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="${RUN_NAME}_${TIMESTAMP}" \
    --resume=true \
    --config_path="$RESUME_CONFIG_PATH" \
    "${EXTRA_ARGS[@]}" \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
fi

echo
echo "=============================================="
echo "✅ 续训启动完成"
echo "📂 输出保存目录: $OUTPUT_DIR"
echo "=============================================="