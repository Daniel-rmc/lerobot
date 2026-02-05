#!/bin/bash
###############################################################################
# Script: train_act.sh
# Desc  : 训练 ACT Policy（使用 Accelerate 多/单卡）
# Author: rmc
# Date  : $(date +%Y-%m-%d)
# Target Dataset: baseline_act_200 (本地自采)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

###############################################
# 参数解析: 支持 --gpu_id=N (手动) 或 --gpu_num=N (自动)
###############################################
GPU_REQUESTED_COUNT=1
SPECIFIC_GPU_ID=""

for arg in "$@"; do
  case $arg in
    --gpu_id=*)
      SPECIFIC_GPU_ID="${arg#*=}";
      ;;
    --gpu_num=*)
      GPU_REQUESTED_COUNT="${arg#*=}";
      ;;
    --help|-h)
      echo "用法: $0 [options]"
      echo "  --gpu_id=N    👉 强制使用特定 GPU (例如: --gpu_id=1)"
      echo "  --gpu_num=N   🤖 自动寻找 N 张空闲 GPU (默认: 1)"
      exit 0 ;;
    *)
      echo "未知参数: $arg"; exit 1 ;;
  esac
done


###############################################
# GPU 选择逻辑
###############################################
if [ -n "$SPECIFIC_GPU_ID" ]; then
  # 【方案 A】手动指定 (最稳健)
  echo "🔧 手动模式: 强制锁定 GPU ID = $SPECIFIC_GPU_ID"
  export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"
  
  # 计算进程数
  NUM_PROCESSES=$(echo "$SPECIFIC_GPU_ID" | awk -F',' '{print NF}')

else
  # 【方案 B】自动检测 (原有逻辑)
  if ! command -v nvidia-smi &>/dev/null; then
    echo "❌ 未找到 nvidia-smi，使用 CPU (实验用途)";
    export CUDA_VISIBLE_DEVICES="";
    NUM_PROCESSES=1
  else
    TOTAL_GPU=$(nvidia-smi -L | wc -l)
    if [ "$TOTAL_GPU" -eq 0 ]; then
      echo "❌ 没有可用 GPU"; exit 1
    fi
    # 简单的按显存空闲排序
    FREE_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
      awk '{print NR-1, $1}' | sort -k2 -n | head -n"$GPU_REQUESTED_COUNT" | awk '{print $1}' | paste -sd, -)
    
    echo "🤖 自动模式: 侦测到空闲 GPU = $FREE_GPUS"
    export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
    NUM_PROCESSES=$(echo "$FREE_GPUS" | awk -F',' '{print NF}')
  fi
fi

echo "✅ 最终环境配置: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-CPU} (world_size=${NUM_PROCESSES})";

###############################################
# 训练超参配置 (可根据资源微调)
###############################################
# 基础训练参数
BATCH_SIZE=${BATCH_SIZE:-50}     
LOG_FREQ=${LOG_FREQ:-200}
NUM_WORKERS=${NUM_WORKERS:-16}
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-500}
# Accelerate 配置
ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}
PORT=${PORT:-29501} # 注意：ACT 脚本端口默认设为 29501

# ACT 专用参数
CHUNK_SIZE=50           
N_ACTION_STEPS=10       
DIM_MODEL=512           

###############################################
# 数据集配置
###############################################
DATASET_REPO_ID="local/IROS" # 不用修改

DATASET_ROOT="/workspace/datasets/IROS/hexagon_2026.1.26_leftarm_next_joint" # 修改

RUN_NAME="IROS_act_hexagon_200_next_fps10" # 修改
TASK="hexagon" # 修改

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"


###############################################
# 自定义修改模型输入特征 (硬编码配置)
###############################################

# ACT 必须要 observation.state
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'

# 归一化映射
POLICY_NORM_MAPPING_JSON='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"MEAN_STD"}'

# 输出特征定义
POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[8]}}'

# Rename Map
RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.state":"observation.state"}'

# 快速检查
if ! echo "$POLICY_INPUT_FEATURES_JSON" | jq -e 'has("observation.state")' >/dev/null 2>&1; then
  echo "⚠️ 警告: 输入特征中未检测到 observation.state。ACT 算法通常需要机器人状态作为输入。"
fi

###################################################
# 数据集检查与 Steps 计算
###################################################
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
echo "🔎 数据集根: $DATASET_ROOT"
if [ -f "$STATS_JSON" ]; then
  echo "✅ 检测到 stats.json: $STATS_JSON"
else
  echo "⚠️ 未找到 stats.json，ACT 归一化可能会出错。"
fi

# 计算 Steps
TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 53820)
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( 20 * STEPS_PER_EPOCH )) 
EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))

###############################################
# 打印关键信息
###############################################
echo "=============================================="
echo "🚀 开始 ACT Policy 训练 (lerobot-train)"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU_VISIBLE: ${CUDA_VISIBLE_DEVICES:-CPU}"
echo "🧾 total_frames=$TOTAL_FRAMES"
echo "🔧 epochs=$EPOCHS_REQUESTED steps_per_epoch=$STEPS_PER_EPOCH total_steps=$STEPS"
echo "📦 per_device_batch=$BATCH_SIZE global_batch=$GLOBAL_BATCH_SIZE world_size=$NUM_PROCESSES"
echo "🎛️ ACT Params: chunk=$CHUNK_SIZE, n_action=$N_ACTION_STEPS, dim=$DIM_MODEL"
echo "=============================================="

# 线程优化
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

# 过滤 Warning
TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi

# 视频解码后端
DATASET_VIDEO_BACKEND="torchcodec"

CMD=(
  "$(which accelerate)" launch \
    --num_processes "$NUM_PROCESSES" \
    --num_machines 1 \
    --dynamo_backend no \
    --mixed_precision "$ACCELERATE_PRECISION" \
    --main_process_port "$PORT" \
    "$(which lerobot-train)" \
    --policy.type=act \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
    --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON" \
    --policy.dim_model="$DIM_MODEL" \
    --policy.n_action_steps="$N_ACTION_STEPS" \
    --policy.chunk_size="$CHUNK_SIZE" \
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