#!/bin/bash
###############################################################################
# Script: train_diffusion_single.sh
# Desc  : 训练 Diffusion Policy（单卡 Python 原生启动版）
# Author: rmc (adapted)
# Date  : $(date +%Y-%m-%d)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 自动定位训练入口脚本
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
      echo "用法: $0 --gpu_id=N";
      exit 0 ;;
    *)
      # 忽略其他参数
      ;;
  esac
done

###############################################
# GPU 强制锁定逻辑（单卡）
###############################################
if [ -z "$SPECIFIC_GPU_ID" ]; then
    echo "❌ 为了防止出错，请显式指定 GPU ID。"
    echo "   用法: ./scripts_rmc/train_diffusion_single.sh --gpu_id=0"
    exit 1
fi

echo "🔧 [系统层] 强制锁定 GPU ID: $SPECIFIC_GPU_ID"
export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"

###############################################
# 数据集 & 训练配置（和 train_diffusion.sh 对齐为单卡版）
###############################################
DATASET_REPO_ID="local/IROS"
DATASET_ROOT="/workspace/datasets/IROS/merged_2026.2.11_A3_leftarm_next_joint"
TASK="A3"
RUN_NAME="IROS_dp_circle_A3_next_fps10"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

# 训练超参
BATCH_SIZE=${BATCH_SIZE:-32}      # 单卡批大小
LOG_FREQ=${LOG_FREQ:-300}
NUM_WORKERS=${NUM_WORKERS:-16}
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}

# Diffusion 专用
NUM_TRAIN_TIMESTEPS=1000      # 训练噪声步数
NUM_INFERENCE_STEPS=50        # 推理去噪步数
BETA_SCHEDULE="squaredcos_cap_v2"
PARAMETERIZATION="epsilon"  # 预测噪声

# 特征定义（与 train_diffusion.sh 一致）
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'
POLICY_NORM_MAPPING_JSON='{"ACTION":"MIN_MAX","STATE":"MIN_MAX","VISUAL":"MEAN_STD"}'
POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[8]}}'
RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.state":"observation.state"}'

# 快速检查：Diffusion 训练必须包含 observation.state
if ! echo "$POLICY_INPUT_FEATURES_JSON" | jq -e 'has("observation.state")' >/dev/null 2>&1; then
  echo "❌ Diffusion Policy 训练必须在 --policy.input_features 里包含 observation.state（否则会在创建模型时报错 robot_state_feature=None）。"
  echo "   请在 POLICY_INPUT_FEATURES_JSON 中加入类似：\"observation.state\":{\"type\":\"STATE\",\"shape\":[7]}"
  exit 1
fi

###############################################
# 数据集检查 & Steps 计算
###############################################
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
echo "🔎 数据集根: $DATASET_ROOT"
if [ -f "$STATS_JSON" ]; then
  echo "✅ 检测到 stats.json: $STATS_JSON"
else
  echo "⚠️ 未找到 stats.json，MEAN_STD 归一化可能失败，请先生成统计。"
fi

TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 14904)
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + BATCH_SIZE - 1) / BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 20 * STEPS_PER_EPOCH ))
EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))

###############################################
# 打印关键信息
###############################################
echo "=============================================="
echo "🚀 开始 Diffusion Policy 训练 (Python 单卡版)"
echo "🎯 物理 GPU: $SPECIFIC_GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧾 total_frames=$TOTAL_FRAMES"
echo "🔧 epochs=$EPOCHS_REQUESTED steps_per_epoch=$STEPS_PER_EPOCH total_steps=$STEPS"
echo "📦 batch_size=$BATCH_SIZE world_size=1 (python 单进程)"
echo "💾 save_freq=$SAVE_FREQ 🔍 eval_freq=$EVAL_FREQ"
echo "🧪 num_train_timesteps=$NUM_TRAIN_TIMESTEPS num_inference_steps=$NUM_INFERENCE_STEPS"
echo "=============================================="

# 线程优化
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

# 静音：torchvision 视频解码弃用提示
TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi

DATASET_VIDEO_BACKEND="torchcodec"

###############################################
# 组装 Python 启动命令
###############################################
CMD=(
  python "$TRAIN_SCRIPT" \
    --policy.type=diffusion \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
    --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON" \
    --policy.num_train_timesteps="$NUM_TRAIN_TIMESTEPS" \
    --policy.num_inference_steps="$NUM_INFERENCE_STEPS" \
    --policy.beta_schedule="$BETA_SCHEDULE" \
    --policy.prediction_type="$PARAMETERIZATION" \
    --dataset.repo_id="$DATASET_REPO_ID" \
    --dataset.root="$DATASET_ROOT" \
    --dataset.tolerance_s=0.00001 \
    --rename_map="$RENAMEMAP_JSON" \
    --output_dir="$OUTPUT_DIR" \
    --job_name="${RUN_NAME}_${TIMESTAMP}" \
    --batch_size="$BATCH_SIZE" \
    --steps="$STEPS" \
    --num_workers="$NUM_WORKERS" \
    --save_checkpoint=true \
    --save_freq="$SAVE_FREQ" \
    --log_freq="$LOG_FREQ" \
    --eval_freq="$EVAL_FREQ" \
    --wandb.enable="${WANDB_ENABLE:-true}" \
    --wandb.disable_artifact=true \
    --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
    --dataset.video_backend="$DATASET_VIDEO_BACKEND"
)

# 注入 resume 参数（如果指定）
if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  if [ -n "$RESUME_CONFIG" ]; then
    CMD+=( --resume=true --config_path="$RESUME_CONFIG" )
  else
    CMD+=( --resume=true )
  fi
fi

echo "🧪 执行命令:"
printf ' %q' "${CMD[@]}"; echo

echo "=============================================="
"${CMD[@]}"
echo "=============================================="
echo "✅ 训练结束"
echo "📂 输出目录: $OUTPUT_DIR"
echo "=============================================="

exit 0
