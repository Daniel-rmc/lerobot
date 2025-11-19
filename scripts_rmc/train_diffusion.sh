#!/bin/bash
###############################################################################
# Script: train_diffusion.sh
# Desc  : 训练 Diffusion Policy (不使用 accelerate, 直接 lerobot-train)
# Author: rmc
# Date  : $(date +%Y-%m-%d)
# Target Dataset: transform_topview (本地自采)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

###############################################
# 参数解析: 仅支持 --gpu_num=N
###############################################
GPU_REQUESTED=1
for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}";
      ;;
    --help|-h)
      echo "用法: $0 --gpu_num=N"; exit 0 ;;
    *)
      echo "未知参数: $arg (仅支持 --gpu_num=N)"; exit 1 ;;
  esac
done

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]] || [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ --gpu_num 必须是正整数"; exit 1
fi

###############################################
# GPU 选择 (简单按显存使用排序)
###############################################
if ! command -v nvidia-smi &>/dev/null; then
  echo "❌ 未找到 nvidia-smi，使用 CPU (实验用途)";
  export CUDA_VISIBLE_DEVICES="";
else
  TOTAL_GPU=$(nvidia-smi -L | wc -l)
  if [ "$TOTAL_GPU" -eq 0 ]; then
    echo "❌ 没有可用 GPU"; exit 1
  fi
  [ "$GPU_REQUESTED" -gt "$TOTAL_GPU" ] && GPU_REQUESTED=$TOTAL_GPU
  FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
    awk '{print NR-1, $1}' | sort -k2 -n | head -n"$GPU_REQUESTED" | awk '{print $1}' | paste -sd, -)
  export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
fi
echo "✅ 使用 GPU: ${CUDA_VISIBLE_DEVICES:-CPU}";

###############################################
# 训练超参配置 (可根据资源微调)
###############################################
RUN_NAME="diffusion_training"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}"

STEPS=${STEPS:-20000}            # 总迭代步数（可用 env 覆盖）
BATCH_SIZE=${BATCH_SIZE:-32}     # 批大小（可用 env 覆盖）
LOG_FREQ=${LOG_FREQ:-200}        # 日志频率（可用 env 覆盖）
SAVE_FREQ=${SAVE_FREQ:-2000}     # 保存频率
EVAL_FREQ=${EVAL_FREQ:-0}        # 不做 eval（可用 env 覆盖）
# 允许外部通过环境变量覆盖，便于 A/B 测
NUM_WORKERS=${NUM_WORKERS:-64}

# Diffusion 专用
NUM_TRAIN_TIMESTEPS=1000      # 训练噪声步数
NUM_INFERENCE_STEPS=50        # 推理去噪步数
BETA_SCHEDULE="squaredcos_cap_v2"
PARAMETERIZATION="epsilon"    # 预测噪声，对应 config 中的 prediction_type

###############################################
# 数据集配置
###############################################
DATASET_REPO_ID="local/robot_manipulation_v3_xense_topview"
DATASET_ROOT="/workspace/lerobot/datasets/transform_topview"
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
echo "🔎 数据集根: $DATASET_ROOT"
if [ -f "$STATS_JSON" ]; then
  echo "✅ 检测到 stats.json: $STATS_JSON"
else
  echo "⚠️ 未找到 stats.json，MEAN_STD 归一化可能失败，请先生成统计。"
fi

###############################################
# 打印关键信息
###############################################
echo "=============================================="
echo "🚀 开始 Diffusion Policy 训练 (lerobot-train)"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU_VISIBLE: ${CUDA_VISIBLE_DEVICES:-CPU}"
echo "🔧 steps=$STEPS batch_size=$BATCH_SIZE num_train_timesteps=$NUM_TRAIN_TIMESTEPS"
echo "=============================================="

# 影响 DataLoader 预取与 CPU 线程，支持环境变量覆盖
# 建议在多进程 DataLoader 下将 OMP/MKL/BLAS 线程数设为 1，避免过度超订阅
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-16}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

# 可选：切换视频解码后端（支持：torchcodec, pyav, video_reader）
DATASET_VIDEO_BACKEND=${DATASET_VIDEO_BACKEND:-}

CMD=(
  lerobot-train
  --policy.type=diffusion
  --policy.repo_id="local/diffusion_training"
  --policy.push_to_hub=false
  --policy.input_features='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.left_camera":{"type":"VISUAL","shape":[3,256,256]},"observation.images.right_camera":{"type":"VISUAL","shape":[3,256,256]},"observation.images.topview_camera":{"type":"VISUAL","shape":[3,256,256]}}'
  --policy.output_features='{"action":{"type":"ACTION","shape":[7]}}'
  --policy.normalization_mapping='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"IDENTITY"}'
  --policy.num_train_timesteps="$NUM_TRAIN_TIMESTEPS"
  --policy.num_inference_steps="$NUM_INFERENCE_STEPS"
  --policy.beta_schedule="$BETA_SCHEDULE"
  --policy.prediction_type="$PARAMETERIZATION"
  --dataset.repo_id="$DATASET_REPO_ID"
  --dataset.root="$DATASET_ROOT"
  --dataset.tolerance_s=0.00001
  --rename_map='{"observation.images.left_camera":"observation.images.camera1","observation.images.right_camera":"observation.images.camera2","observation.images.topview_camera":"observation.images.camera3"}'
  --output_dir="$OUTPUT_DIR"
  --job_name="${RUN_NAME}_${TIMESTAMP}"
  --batch_size="$BATCH_SIZE"
  --steps="$STEPS"
  --num_workers="$NUM_WORKERS"
  --save_checkpoint=true
  --save_freq="$SAVE_FREQ"
  --log_freq="$LOG_FREQ"
  --eval_freq="$EVAL_FREQ"
  --wandb.enable="${WANDB_ENABLE:-true}"
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
)

# 如指定了解码后端，则附加参数
if [ -n "$DATASET_VIDEO_BACKEND" ]; then
  CMD+=( --dataset.video_backend="$DATASET_VIDEO_BACKEND" )
fi

echo "🧪 预览命令:"
printf ' %q' "${CMD[@]}"; echo

###############################################
# 执行训练
###############################################
"${CMD[@]}"

echo "=============================================="
echo "✅ 训练结束"
echo "📂 输出目录: $OUTPUT_DIR"
echo "=============================================="

exit 0