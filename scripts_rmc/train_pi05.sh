#!/bin/bash
###############################################################################
#+ Script Name : train_pi05.sh
#+ Author      : Daniel_rmc (modified)
#+ Created     : 2025-10-29
#+ Description : PI05 训练脚本（基于 Accelerate）
#+               支持通过 --policy.input_features / --policy_input_features
#+               指定输入 feature（以及可选的 --rename_map 和 --policy.normalization_mapping）
###############################################################################

set -e
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# 默认值
GPU_REQUESTED=2
VALID_ARG=false
USER_GPU_IDS=""
FAST_MODE=false

# 默认 policy input / rename / norm mapping（可按需修改或通过 CLI 覆盖）
POLICY_INPUT_FEATURES_JSON='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.camera0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.camera1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.camera3":{"type":"VISUAL","shape":[3,480,640]}}'
# 默认 rename_map（可选）。保持非空以通过严格校验。
RENAMEMAP_JSON='{"observation.images.left_camera":"observation.images.camera0","observation.images.right_camera":"observation.images.camera1","observation.images.topview_camera":"observation.images.camera3"}'
# 默认归一化映射
POLICY_NORM_MAPPING_JSON='{"ACTION":"MEAN_STD","STATE":"MEAN_STD","VISUAL":"MEAN_STD"}'
# 默认输出特征（可按需修改和硬编码替换）
POLICY_OUTPUT_FEATURES_JSON='{"action":{"type":"ACTION","shape":[7]}}'

for arg in "$@"; do
  case $arg in
    --gpu_num=*)
      GPU_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --epochs=*)
      EPOCHS_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --epochs_requested=*)
      EPOCHS_REQUESTED="${arg#*=}"
      VALID_ARG=true
      ;;
    --gpu_ids=*)
      USER_GPU_IDS="${arg#*=}"
      VALID_ARG=true
      ;;
    --gpu_id=*|--gpu=*)
      USER_GPU_IDS="${arg#*=}"
      GPU_REQUESTED=1
      VALID_ARG=true
      ;;
    --fast|--fast_mode)
      FAST_MODE=true
      VALID_ARG=true
      ;;
    --policy.input_features=*|--policy_input_features=*)
      POLICY_INPUT_FEATURES_JSON="${arg#*=}"
      VALID_ARG=true
      ;;
    --rename_map=*)
      RENAMEMAP_JSON="${arg#*=}"
      VALID_ARG=true
      ;;
    --policy.normalization_mapping=*|--policy_norm_mapping=*)
      POLICY_NORM_MAPPING_JSON="${arg#*=}"
      VALID_ARG=true
      ;;
    --help|-h)
      echo "用法: $0 [--gpu_num=N] [--gpu_ids=ID[,ID2,...]] [--fast] [--policy.input_features='JSON'] [--rename_map='JSON'] [--policy.normalization_mapping='JSON']"
      echo "示例: $0 --policy.input_features='{""observation.state"":{""type"":""STATE"",""shape"": [7]}}'"
      exit 0
      ;;
    *)
      echo "❌ 未知参数: ${arg}"
      echo "👉 正确写法示例: --gpu_num=2 或 --gpu_id=1 / --gpu_ids=0,2 / --fast / --policy.input_features='{...}'"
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

EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-0}
if ! [[ "$EPOCHS_REQUESTED" =~ ^[0-9]+$ ]]; then
  echo "❌ 参数 --epochs 的值必须是非负整数，例如 --epochs=200"
  exit 1
fi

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

if [ -n "$USER_GPU_IDS" ]; then
  USED_GPUS="$(echo "$USER_GPU_IDS" | tr -d '[:space:]')"
  if ! [[ "$USED_GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "❌ 参数 --gpu_ids 格式错误，应为逗号分隔的索引，如 --gpu_ids=0,2"
    exit 1
  fi
  IFS=',' read -r -a GPU_IDX_ARR <<< "$USED_GPUS"
  for idx in "${GPU_IDX_ARR[@]}"; do
    if [ "$idx" -lt 0 ] || [ "$idx" -ge "$GPU_COUNT" ]; then
      echo "❌ 指定 GPU 索引 $idx 越界（0..$((GPU_COUNT-1))）"
      exit 1
    fi
  done
  GPU_REQUESTED=${#GPU_IDX_ARR[@]}
else
  USED_GPUS=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
    awk '{print NR-1 " " $1}' | sort -k2 -n | head -n"${GPU_REQUESTED}" | \
    awk '{print $1}' | tr '\n' ',' | sed 's/,$//')
fi

export CUDA_VISIBLE_DEVICES="$USED_GPUS"
NUM_PROCESSES="$GPU_REQUESTED"

if [ "$NUM_PROCESSES" -eq 1 ]; then
  DEVICE="cuda:0"
  POLICY_DEVICE_ARG="--policy.device=cuda:0"
  echo "🟢 单卡训练，使用 GPU ID: ${USED_GPUS}"
else
  DEVICE="cuda"
  POLICY_DEVICE_ARG="--policy.device=cuda"
  echo "🟢 多卡并行训练，GPU IDs: ${USED_GPUS}"
fi

echo "📊 检测到 ${GPU_COUNT} 张 GPU，计划使用 ${NUM_PROCESSES} 张进行训练"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo

TASK="pi05"
RUN_NAME="pi05_training"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# 将输出放到 outputs/<task>/ 下，便于按任务归档
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

DATASET_REPO_ID="local/IROS_pi05"
# 数据集根路径（按需修改）
DATASET_ROOT="/workspace/datasets/transform_topview20251207"
PRETRAINED_MODEL_PATH="lerobot/pi05_base"

echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 使用设备: $DEVICE"
echo "🧠 GPU 数: $NUM_PROCESSES"
echo "=============================================="
echo

echo "📦 per_device_batch=$BATCH_SIZE global_batch=$GLOBAL_BATCH_SIZE"
if [ "$EPOCHS_REQUESTED" -gt 0 ]; then
  echo "🔁 epochs=$EPOCHS_REQUESTED steps_per_epoch=$STEPS_PER_EPOCH total_steps=$STEPS"
  echo "💾 save_freq=$SAVE_FREQ 🔍 eval_freq=$EVAL_FREQ"
else
  echo "🔁 steps=$STEPS"
  echo "💾 save_freq=$SAVE_FREQ 🔍 eval_freq=$EVAL_FREQ"
fi
echo

DS_DIR="${DATASET_ROOT%/}"
STATS_JSON="${DS_DIR}/meta/stats.json"

echo "🔎 数据集目录: ${DS_DIR}"
if [ -f "${STATS_JSON}" ]; then
  echo "✅ 发现 stats: ${STATS_JSON}"
  python - "${STATS_JSON}" << 'PY_INSPECT_STATS' || true
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
try:
  data = json.loads(path.read_text())
except Exception as e:
  print(f"[WARN] 无法读取 {path}: {e}")
  sys.exit(0)

def get(lst, *keys):
  cur = lst
  try:
    for k in keys:
      cur = cur[k]
    return cur
  except Exception:
    return None

def pfx(name, val):
  if val is None:
    print(f"{name}: <missing>")
  else:
    print(f"{name}: {val}")

print("--- Dataset stats preview ---")
pfx("action.mean", get(data, "action", "mean"))
pfx("action.std",  get(data, "action", "std"))
pfx("observation.state.mean", get(data, "observation.state", "mean"))
pfx("observation.state.std",  get(data, "observation.state", "std"))
print("-----------------------------")
PY_INSPECT_STATS
else
  echo "⚠️ 未找到 ${STATS_JSON}。训练仍可继续，但将缺失你数据集的统计。"
fi

ACCELERATE_PRECISION="bf16"
POLICY_DTYPE="bfloat16"
PORT=29500
BATCH_SIZE=32
SCHEDULER_DECAY=20000
LOG_FREQ=200
NUM_WORKERS=32

INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
TOTAL_FRAMES=$(jq '.total_frames' "$INFO_JSON" 2>/dev/null || echo 53820)
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
if [ "$EPOCHS_REQUESTED" -gt 0 ]; then
  STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
  SAVE_FREQ=$(( 10 * STEPS_PER_EPOCH ))
  EVAL_FREQ=$(( 5 * STEPS_PER_EPOCH ))
else
  STEPS=${STEPS:-100000}
  SAVE_FREQ=${SAVE_FREQ:-10000}
  EVAL_FREQ=${EVAL_FREQ:-20000}
fi

if [ "$FAST_MODE" = true ]; then
  POLICY_COMPILE_ARG="--policy.compile_model=false"
  POLICY_GC_ARG="--policy.gradient_checkpointing=false"
  echo "⚡ 启用快速模式：关闭 compile 与 gradient checkpointing"
else
  POLICY_COMPILE_ARG="--policy.compile_model=true"
  POLICY_GC_ARG="--policy.gradient_checkpointing=true"
fi

echo "=============================================="
echo "📦 policy.input_features: $POLICY_INPUT_FEATURES_JSON"
echo "📦 rename_map: $RENAMEMAP_JSON"
echo "📦 policy.normalization_mapping: $POLICY_NORM_MAPPING_JSON"
echo "=============================================="

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.tolerance_s=0.00001 \
  --rename_map="$RENAMEMAP_JSON" \
  --policy.type="pi05" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --policy.repo_id="local/pi05_training" \
  --policy.push_to_hub=false \
  --policy.pretrained_path="${PRETRAINED_MODEL_PATH}" \
  --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
  --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON" \
  $POLICY_COMPILE_ARG \
  $POLICY_GC_ARG \
  --wandb.enable=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}" \
  --policy.dtype="$POLICY_DTYPE" \
  --steps="$STEPS" \
  --eval_freq="$EVAL_FREQ" \
  --log_freq="$LOG_FREQ" \
  --num_workers="$NUM_WORKERS" \
  --save_checkpoint=true \
  --save_freq="$SAVE_FREQ" \
  --policy.scheduler_decay_steps="$SCHEDULER_DECAY" \
  $POLICY_DEVICE_ARG \
  --batch_size="$BATCH_SIZE" \
  --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON"

echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 结果保存目录: $OUTPUT_DIR"
echo "=============================================="
