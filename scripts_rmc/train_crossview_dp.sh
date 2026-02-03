#!/bin/bash
###############################################################################
# Script: train_crossview_dp.sh
# Desc  : 训练 CrossView Diffusion Policy（使用 Accelerate 多/单卡）
# Author: rmc
# Date  : $(date +%Y-%m-%d)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

###############################################
# 参数解析: 支持 --gpu_id=N (手动) 或 --gpu_num=N (自动)
###############################################
GPU_REQUESTED=1
SPECIFIC_GPU_ID=""
RESUME=false
RESUME_CONFIG=""

###############################################
# 自定义修改模型输入特征
###############################################
# 必须包含 target_cam_key 和 context_cam_keys
# 注意：key 名必须与你数据集 meta/info.json 里的 feature key 一致
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'

# 归一化映射
POLICY_NORM_MAPPING_JSON='{"ACTION":"MIN_MAX","STATE":"MIN_MAX","VISUAL":"MEAN_STD"}'

# 输出特征定义
POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[8]}}'

# rename_map：必须“非空”才会绕过严格校验；identity 即可
RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.state":"observation.state"}'

# CrossView 关键参数
TARGET_CAM_KEY="observation.images.cam0"
CONTEXT_CAM_KEYS='["observation.images.cam1","observation.images.cam3"]'
IMAGE_SIZE=224
PATCH_SIZE=16
MASK_RATIO_MIN=0.0
MASK_RATIO_MAX=0.0
N_OBS_STEPS=2
N_ACTION_STEPS=8

# Diffusion 参数
NUM_TRAIN_TIMESTEPS=1000
NUM_INFERENCE_STEPS=50
BETA_SCHEDULE="squaredcos_cap_v2"
PARAMETERIZATION="epsilon"

# 预训练 CrossView Encoder 权重（可选）
PRETRAINED_CROSSVIEW_PATH="${PRETRAINED_CROSSVIEW_PATH:-}"

for arg in "$@"; do
  case $arg in
    --gpu_id=*)
      SPECIFIC_GPU_ID="${arg#*=}";
      ;;
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}";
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
      echo "用法: $0 [--gpu_id=N] [--gpu_num=N]"; exit 0 ;;
    *)
      echo "未知参数: $arg"; exit 1 ;;
  esac
done

###############################################
# GPU 选择 (简单按显存使用排序) + 设置 Accelerate world size
###############################################
if [ -n "$SPECIFIC_GPU_ID" ]; then
  echo "🔧 手动模式: 强制锁定 GPU ID = $SPECIFIC_GPU_ID"
  export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"
  NUM_PROCESSES=1
else
  if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ 未找到 nvidia-smi，使用 CPU (实验用途)";
    export CUDA_VISIBLE_DEVICES="";
    NUM_PROCESSES=1
  else
    if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]] || [ "$GPU_REQUESTED" -le 0 ]; then
      echo "❌ --gpu_num 必须是正整数"; exit 1
    fi
    TOTAL_GPU=$(nvidia-smi -L | wc -l)
    if [ "$TOTAL_GPU" -eq 0 ]; then
      echo "❌ 没有可用 GPU"; exit 1
    fi
    [ "$GPU_REQUESTED" -gt "$TOTAL_GPU" ] && GPU_REQUESTED=$TOTAL_GPU
    FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
      awk '{print NR-1, $1}' | sort -k2 -n | head -n"$GPU_REQUESTED" | awk '{print $1}' | paste -sd, -)
    export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
    NUM_PROCESSES=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F',' '{print NF}')
  fi
fi
echo "✅ 使用 GPU: ${CUDA_VISIBLE_DEVICES:-CPU}";

###############################################
# 数据集配置
###############################################
DATASET_REPO_ID="local/IROS"
DATASET_ROOT="/workspace/datasets/IROS/merged_2026.1.22_leftarm_next_eep"
TASK="circle"
RUN_NAME="IROS_crossview_dp_circle_200_next_fps10"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

###############################################
# 训练超参配置 (可根据资源微调)
###############################################
BATCH_SIZE=${BATCH_SIZE:-24}
LOG_FREQ=${LOG_FREQ:-300}
NUM_WORKERS=${NUM_WORKERS:-16}
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}

# 混合精度（通过环境变量控制）
ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}

###############################################
# 数据集检查
###############################################
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
echo "🔎 数据集根: $DATASET_ROOT"
if [ -f "$STATS_JSON" ]; then
  echo "✅ 检测到 stats.json: $STATS_JSON"
else
  echo "⚠️ 未找到 stats.json，MEAN_STD 归一化可能失败，请先生成统计。"
fi

# 依据数据集帧数与批大小计算 steps_per_epoch/steps/save_freq/eval_freq
TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 14904)
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 20 * STEPS_PER_EPOCH ))
EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))

###############################################
# 打印关键信息
###############################################
echo "=============================================="
echo "🚀 开始 CrossView Diffusion Policy 训练 (lerobot-train)"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU_VISIBLE: ${CUDA_VISIBLE_DEVICES:-CPU}"
echo "🧾 total_frames=$TOTAL_FRAMES"
echo "🔧 epochs=$EPOCHS_REQUESTED steps_per_epoch=$STEPS_PER_EPOCH total_steps=$STEPS"
echo "📦 per_device_batch=$BATCH_SIZE global_batch=$GLOBAL_BATCH_SIZE world_size=$NUM_PROCESSES (accelerate)"
echo "💾 save_freq=$SAVE_FREQ 🔍 eval_freq=$EVAL_FREQ"
echo "=============================================="

# 影响 DataLoader 预取与 CPU 线程，支持环境变量覆盖
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

# 静音：torchvision 视频解码弃用提示（会在多 worker 下刷屏）
TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi

# 可选：切换视频解码后端（支持：torchcodec, pyav, video_reader）
DATASET_VIDEO_BACKEND="torchcodec"

CMD=(
  "${PYTHON_BIN:-python}" \
    /workspace/lerobot/src/lerobot/scripts/lerobot_train.py \
    --policy.type=crossview_dp \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
    --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON" \
    --policy.target_cam_key="$TARGET_CAM_KEY" \
    --policy.context_cam_keys="$CONTEXT_CAM_KEYS" \
    --policy.image_size="$IMAGE_SIZE" \
    --policy.patch_size="$PATCH_SIZE" \
    --policy.mask_ratio_min="$MASK_RATIO_MIN" \
    --policy.mask_ratio_max="$MASK_RATIO_MAX" \
    --policy.n_obs_steps="$N_OBS_STEPS" \
    --policy.n_action_steps="$N_ACTION_STEPS" \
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
    --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
)

if [ -n "$PRETRAINED_CROSSVIEW_PATH" ]; then
  CMD+=( --policy.pretrained_crossview_path="$PRETRAINED_CROSSVIEW_PATH" )
fi

if [ -n "$DATASET_VIDEO_BACKEND" ]; then
  CMD+=( --dataset.video_backend="$DATASET_VIDEO_BACKEND" )
fi

if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  if [ -n "$RESUME_CONFIG" ]; then
    CMD+=( --resume=true --config_path="$RESUME_CONFIG" )
  else
    CMD+=( --resume=true )
  fi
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
