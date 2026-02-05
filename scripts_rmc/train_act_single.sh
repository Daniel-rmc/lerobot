#!/bin/bash
###############################################################################
# Script: train_act.sh (Python 原生启动版)
# Desc  : 训练 ACT Policy (跳过 accelerate launch，直接用 python)
# Author: rmc
# Date  : $(date +%Y-%m-%d)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 自动定位训练入口脚本
# 根据之前的日志，你的训练脚本在 src/lerobot/scripts/lerobot_train.py
TRAIN_SCRIPT="$REPO_ROOT/src/lerobot/scripts/lerobot_train.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    # 如果找不到源码文件，尝试用 PATH 里的 lerobot-train
    echo "⚠️ 未在源码目录找到 lerobot_train.py，尝试使用系统命令..."
    TRAIN_SCRIPT=$(which lerobot-train)
fi

###############################################
# 参数解析
###############################################
SPECIFIC_GPU_ID=""
RESUME=false
RESUME_CONFIG=""

for arg in "$@"; do
  case $arg in
    --gpu_id=*)
      SPECIFIC_GPU_ID="${arg#*=}";
      ;;
    --resume)
      RESUME=true;
      ;;
    --resume=*)
      RESUME="${arg#*=}";
      ;;
    --config_path=*)
      RESUME_CONFIG="${arg#*=}";
      ;;
    --help|-h)
      echo "用法: $0 --gpu_id=N"
      exit 0 ;;
    *)
      # 忽略其他参数
      ;;
  esac
done

###############################################
# GPU 强制锁定逻辑
###############################################
if [ -z "$SPECIFIC_GPU_ID" ]; then
    echo "❌ 为了防止出错，请显式指定 GPU ID。"
    echo "   用法: ./scripts_rmc/train_act.sh --gpu_id=1"
    exit 1
fi

echo "🔧 [系统层] 强制锁定 GPU ID: $SPECIFIC_GPU_ID"
export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"

# 再次确认：对于 Python 进程来说，它只能看到这一张卡
# 所以 world_size=1, device_id 永远是 cuda:0 (逻辑编号)
NUM_PROCESSES=$(echo "$SPECIFIC_GPU_ID" | awk -F',' '{print NF}')

###############################################
# 配置部分
###############################################
DATASET_REPO_ID="local/IROS" # 不用修改

DATASET_ROOT="/workspace/datasets/IROS/hexagon_2026.1.26_leftarm_next_joint" # 修改
RUN_NAME="IROS_act_hexagon_200_next_fps10" # 修改
TASK="hexagon" # 修改

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

BATCH_SIZE=${BATCH_SIZE:-50}
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}

# ACT 特征定义
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'
POLICY_NORM_MAPPING_JSON='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"MEAN_STD"}'
POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[8]}}'
RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.state":"observation.state"}'


# 计算 Steps
INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 53820)
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + BATCH_SIZE - 1) / BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 20 * STEPS_PER_EPOCH )) 
EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))

echo "=============================================="
echo "🚀 启动 Python 训练脚本 (无 accelerate)"
echo "🎯 物理 GPU: $SPECIFIC_GPU_ID"
echo "📁 输出目录: $OUTPUT_DIR"
echo "=============================================="

# 线程优化
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 启动命令
# 注意：移除了所有 accelerate 相关的参数 (--num_processes, --mixed_precision 等)
# 仅保留 lerobot 自身的参数
CMD=(
  python "$TRAIN_SCRIPT" \
    --policy.type=act \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
    --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON" \
    --policy.dim_model=512 \
    --policy.n_action_steps=10 \
    --policy.chunk_size=50 \
    --dataset.repo_id="$DATASET_REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --dataset.tolerance_s=0.00001 \
    --rename_map="$RENAMEMAP_JSON" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="${RUN_NAME}_${TIMESTAMP}" \
    --batch_size="$BATCH_SIZE" \
    --steps="$STEPS" \
    --num_workers=16 \
    --save_checkpoint=true \
    --save_freq="$SAVE_FREQ" \
    --log_freq=200 \
    --eval_freq="$EVAL_FREQ" \
    --wandb.enable=true \
    --wandb.disable_artifact=true \
    --dataset.video_backend="torchcodec"
)

# 注入 resume 参数（如果指定）
if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  if [ -n "$RESUME_CONFIG" ]; then
    CMD+=( --resume=true --config_path="$RESUME_CONFIG" )
  else
    CMD+=( --resume=true )
  fi
fi

# 注意：最后加了 --device=cuda 和 --use_amp=true 来手动开启混合精度(如果代码支持)
# 如果脚本报错 unrecognized argument --use_amp，请删掉这一行，因为这通常由 accelerate 处理

echo "🧪 执行命令:"
echo "${CMD[@]}"
echo

"${CMD[@]}"