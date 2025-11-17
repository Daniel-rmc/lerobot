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

# 统一定位仓库根目录，确保在 scripts_rmc 下运行也能找到路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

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
OUTPUT_DIR="$REPO_ROOT/outputs/${RUN_NAME}_${TIMESTAMP}"

echo "=============================================="
echo "🚀 启动训练任务: $RUN_NAME"
echo "🕒 时间戳: $TIMESTAMP"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🎯 使用设备: $DEVICE"
echo "🧠 GPU数量: $NUM_PROCESSES"
echo "=============================================="
echo

########################################
#数据集与模型路径（集中定义，避免重复写串）
########################################
#默认挂载路径；若有其它位置，可统一改这里
DATASET_REPO_ID="local/robot_manipulation_v3_xense_topview"
DATASET_ROOT="/workspace/lerobot/datasets/transform_topview"
# SmolVLA 预训练基座（处理器与权重在该路径下解析）
SMOLVLA_BASE_PATH="lerobot/smolvla_base"
POLICY_REPO_ID="local/smolvla_training"

########################################
# 🧪 训练前自检：确保使用数据集自己的 stats
########################################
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
  echo "   建议：确认录制/转换阶段已写入 meta/stats.json，或使用工具脚本离线计算并写回。"
fi

########################################
# ⚙️ 训练参数
########################################
ACCELERATE_PRECISION="bf16"
PORT=29501
STEPS=10000
BATCH_SIZE=64
# 每 2000 步保存一次 checkpoint
SAVE_FREQ=2000
# 评估频率（如不需要中途评估可设为0提升速度）
EVAL_FREQ=0
# 日志频率（控制 stdout/wandb 记录开销）
LOG_FREQ=200
# 数据加载进程数（可按 CPU 核心调整）
NUM_WORKERS=32
########################################
# 🚀 启动训练
########################################
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=0
export NCCL_P2P_DISABLE=0
export CUDA_LAUNCH_BLOCKING=1

accelerate launch \
  --num_processes "$NUM_PROCESSES" \
  --mixed_precision "$ACCELERATE_PRECISION" \
  --main_process_port "$PORT" \
  "$REPO_ROOT/src/lerobot/scripts/lerobot_train.py" \
  --policy.path="${SMOLVLA_BASE_PATH}" \
  --policy.repo_id="${POLICY_REPO_ID}" \
  --policy.empty_cameras=1 \
  --policy.push_to_hub=false \
  --policy.input_features='{"observation.state":{"type":"STATE","shape":[8]},"observation.images.camera1":{"type":"VISUAL","shape":[3,256,256]},"observation.images.camera2":{"type":"VISUAL","shape":[3,256,256]},"observation.images.camera3":{"type":"VISUAL","shape":[3,256,256]}}' \
  --policy.output_features='{"action":{"type":"ACTION","shape":[7]}}' \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.tolerance_s=0.00001 \
  --rename_map='{"observation.images.left_camera":"observation.images.camera1","observation.images.right_camera":"observation.images.camera2","observation.images.topview_camera":"observation.images.camera3"}' \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${RUN_NAME}_${TIMESTAMP}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${STEPS}" \
  --num_workers="${NUM_WORKERS}" \
  --save_checkpoint=true \
  --save_freq="${SAVE_FREQ}" \
  --log_freq="${LOG_FREQ}" \
  --eval_freq="${EVAL_FREQ}" \
  --wandb.enable=true \
  --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
########################################
# ✅ 结束提示
########################################
echo
echo "=============================================="
echo "✅ 训练完成！"
echo "📂 输出保存目录: $OUTPUT_DIR"
echo
