#!/bin/bash
###############################################################################
# Script: train_diffusion_visuotactile.sh
# Desc  : 训练 Diffusion Visuotactile Policy（使用 Accelerate 多/单卡）
# Author: AI Assistant
# Date  : $(date +%Y-%m-%d)
# Target Dataset: IROS precision assembly with visuotactile fusion
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

###############################################
# 参数解析
###############################################
GPU_REQUESTED=1
RESUME=false
RESUME_CONFIG=""

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}";
      ;;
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
      echo "用法: $0 [options]"
      echo "  --gpu_num=N          🤖 自动寻找 N 张空闲 GPU"
      echo "  --gpu_id=N           👉 强制使用特定 GPU"
      echo "  --resume             🔄 从checkpoint恢复训练"
      echo "  --config_path=PATH   📁 指定train_config.json路径"
      exit 0 ;;
    *)
      echo "未知参数: $arg"; exit 1 ;;
  esac
done

###############################################
# GPU 选择逻辑
###############################################
if [ -n "${SPECIFIC_GPU_ID:-}" ]; then
  echo "🔧 手动模式: GPU ID = $SPECIFIC_GPU_ID"
  export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"
  NUM_PROCESSES=$(echo "$SPECIFIC_GPU_ID" | awk -F',' '{print NF}')
else
  if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ 未找到 nvidia-smi";
    export CUDA_VISIBLE_DEVICES="";
    NUM_PROCESSES=1
  else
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
echo "✅ GPU: ${CUDA_VISIBLE_DEVICES:-CPU} (world_size=${NUM_PROCESSES})";

###############################################
# 数据集配置
###############################################
DATASET_REPO_ID="local/IROS"
DATASET_ROOT="/workspace/datasets/IROS/merged_2026.1.22_leftarm_next_joint"
TASK="merged"
RUN_NAME="IROS_dp_visuotactile_merged_200_next_fps10"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

###############################################
# 训练超参配置
###############################################
BATCH_SIZE=${BATCH_SIZE:-32}
LOG_FREQ=${LOG_FREQ:-300}
NUM_WORKERS=${NUM_WORKERS:-16}
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}
ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}
PORT=${PORT:-29505}

# Diffusion 专用参数
NUM_TRAIN_TIMESTEPS=100
NUM_INFERENCE_STEPS=50
BETA_SCHEDULE="squaredcos_cap_v2"
PREDICTION_TYPE="epsilon"
HORIZON=16
N_ACTION_STEPS=8

###############################################
# 输入特征配置
###############################################
# Diffusion Visuotactile 需要: observation.state + visual cameras + tactile camera
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam4":{"type":"TACTILE","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'

# 归一化：Diffusion一般用MIN_MAX for state/action, MEAN_STD for images
POLICY_NORM_MAPPING_JSON='{"ACTION":"MIN_MAX","STATE":"MIN_MAX","VISUAL":"MEAN_STD","TACTILE":"MEAN_STD"}'

POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[8]}}'

RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.images.cam4":"observation.images.cam4","observation.state":"observation.state"}'

# 检查
if ! echo "$POLICY_INPUT_FEATURES_JSON" | jq -e 'has("observation.state")' >/dev/null 2>&1; then
  echo "❌ Diffusion必须包含observation.state"
  exit 1
fi

if ! echo "$POLICY_INPUT_FEATURES_JSON" | jq -e 'has("observation.images.cam4")' >/dev/null 2>&1; then
  echo "❌ 缺少触觉相机cam4"
  exit 1
fi

###################################################
# 数据集检查与 Steps 计算
###################################################
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
echo "🔎 数据集根: $DATASET_ROOT"
if [ -f "$STATS_JSON" ]; then
  echo "✅ 检测到 stats.json"
else
  echo "⚠️ 未找到 stats.json"
fi

TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 21884)
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 20 * STEPS_PER_EPOCH ))
EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))

###############################################
# Resume检查
###############################################
if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  if [ -z "$RESUME_CONFIG" ]; then
    echo "❌ 错误: --resume 需要 --config_path"
    exit 1
  fi
  if [ ! -f "$RESUME_CONFIG" ]; then
    echo "❌ 配置文件不存在: $RESUME_CONFIG"
    exit 1
  fi
  echo "🔄 Resume模式: $RESUME_CONFIG"
fi

###############################################
# 打印关键信息
###############################################
echo "=============================================="
if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  echo "🔄 恢复 Diffusion Visuotactile Policy 训练"
else
  echo "🚀 开始 Diffusion Visuotactile Policy 训练"
fi
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU: ${CUDA_VISIBLE_DEVICES:-CPU}"
echo "🧾 total_frames=$TOTAL_FRAMES"
echo "🔧 epochs=$EPOCHS_REQUESTED steps=$STEPS"
echo "📦 batch=$BATCH_SIZE global_batch=$GLOBAL_BATCH_SIZE"
echo "🎛️ Diffusion: horizon=$HORIZON, n_action=$N_ACTION_STEPS"
echo "    timesteps=$NUM_TRAIN_TIMESTEPS, inference_steps=$NUM_INFERENCE_STEPS"
echo "🤖 Visuotactile Fusion:"
echo "    ✓ Visual=[cam0,cam1,cam3] Tactile=[cam4]"
echo "    ✓ Temporal Adaptive Fusion (n_obs_steps=2)"
echo "    ✓ True Modality Fusion"
echo "    ✓ Contrastive + Reconstruction + Sparsity Loss"
echo "=============================================="

# 环境优化
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi

DATASET_VIDEO_BACKEND="torchcodec"

CMD=(
  "$(which accelerate)" launch \
    --num_processes "$NUM_PROCESSES" \
    --num_machines 1 \
    --dynamo_backend no \
    --mixed_precision "$ACCELERATE_PRECISION" \
    --main_process_port "$PORT" \
    "$(which lerobot-train)" \
    --policy.type=diffusion_visuotactile \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
    --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON" \
    --policy.horizon="$HORIZON" \
    --policy.n_action_steps="$N_ACTION_STEPS" \
    --policy.n_obs_steps=2 \
    --policy.num_train_timesteps="$NUM_TRAIN_TIMESTEPS" \
    --policy.num_inference_steps="$NUM_INFERENCE_STEPS" \
    --policy.beta_schedule="$BETA_SCHEDULE" \
    --policy.prediction_type="$PREDICTION_TYPE" \
    --policy.visual_cameras='["observation.images.cam0","observation.images.cam1","observation.images.cam3"]' \
    --policy.tactile_camera="observation.images.cam4" \
    --policy.adaptive_fusion=true \
    --policy.fusion_gate_hidden_dim=128 \
    --policy.fusion_num_heads=8 \
    --policy.use_temporal_fusion=true \
    --policy.contrastive_weight=0.1 \
    --policy.reconstruction_weight=0.5 \
    --policy.sparsity_weight=0.05 \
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
    --wandb.notes="Diffusion_Visuotactile_${RUN_NAME}_${TIMESTAMP}"
)

if [ -n "$DATASET_VIDEO_BACKEND" ]; then
  CMD+=( --dataset.video_backend="$DATASET_VIDEO_BACKEND" )
fi

if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  CMD+=( --resume=true --config_path="$RESUME_CONFIG" )
  echo "🔄 将从checkpoint恢复"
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
