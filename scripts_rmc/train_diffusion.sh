#!/bin/bash
###############################################################################
# Script: train_diffusion.sh
# Desc  : 训练 Diffusion Policy（使用 Accelerate 多/单卡）
# Author: rmc
# Date  : $(date +%Y-%m-%d)
# Target Dataset: baseline_50 (本地自采)
###############################################################################
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

###############################################
# 参数解析: 仅支持 --gpu_num=N
###############################################
GPU_REQUESTED=1
RESUME=false
RESUME_CONFIG=""
###############################################
# 自定义修改模型输入特征
#
# - 只用哪些相机：在 JSON 里只写对应的 observation.images.* keys
# - 不用 state：不写 observation.state
# - 重要：如果你的 dataset/environment 里还有额外 features（比如 observation.state 或其它 cam），
#   make_policy 可能会严格校验并报错。解决办法：给一个“非空”的 rename_map（哪怕是 identity）。
###############################################

# Diffusion Policy 当前实现里会无条件访问 robot_state_feature：
#   global_cond_dim = self.config.robot_state_feature.shape[0]
# 因此必须在 input_features 里包含 observation.state（并保证 shape 维度正确）。
# 注意：key 名必须与你数据集 meta/info.json 里的 feature key 一致（常见是 observation.images.cam0 等）。

# 例：用三路相机 cam0/cam1/cam3 + state（派生数据集：state_dim=7）
POLICY_INPUT_FEATURES_JSON='{"observation.images.cam0":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam1":{"type":"VISUAL","shape":[3,480,640]},"observation.images.cam3":{"type":"VISUAL","shape":[3,480,640]},"observation.state":{"type":"STATE","shape":[7]}}'

# 归一化映射：包含 STATE 增量action 使用MEAN_STD，绝对量使用MIN_MAX
POLICY_NORM_MAPPING_JSON='{"ACTION":"MIN_MAX","STATE":"MIN_MAX","VISUAL":"MEAN_STD"}'

# output_features='{"action":{"type":"ACTION","shape":[7]}}'注意修改这个地方。

# rename_map：必须“非空”才会绕过严格校验；identity 即可
RENAMEMAP_JSON='{"observation.images.cam0":"observation.images.cam0","observation.images.cam1":"observation.images.cam1","observation.images.cam3":"observation.images.cam3","observation.state":"observation.state"}'

# 快速检查：Diffusion 训练必须包含 observation.state
if ! echo "$POLICY_INPUT_FEATURES_JSON" | jq -e 'has("observation.state")' >/dev/null 2>&1; then
  echo "❌ Diffusion Policy 训练必须在 --policy.input_features 里包含 observation.state（否则会在创建模型时报错 robot_state_feature=None）。"
  echo "   请在 POLICY_INPUT_FEATURES_JSON 中加入类似：\"observation.state\":{\"type\":\"STATE\",\"shape\":[28]}"
  exit 1
fi

for arg in "$@"; do
  case $arg in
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
      echo "用法: $0 --gpu_num=N"; exit 0 ;;
    *)
      echo "未知参数: $arg"; exit 1 ;;
  esac
done

if ! [[ "$GPU_REQUESTED" =~ ^[0-9]+$ ]] || [ "$GPU_REQUESTED" -le 0 ]; then
  echo "❌ --gpu_num 必须是正整数"; exit 1
fi

###############################################
# GPU 选择 (简单按显存使用排序) + 设置 Accelerate world size
###############################################
if ! command -v nvidia-smi &>/dev/null; then
  echo "❌ 未找到 nvidia-smi，使用 CPU (实验用途)";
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
echo "✅ 使用 GPU: ${CUDA_VISIBLE_DEVICES:-CPU} (world_size=${NUM_PROCESSES})";

###############################################
# 数据集配置
###############################################
DATASET_REPO_ID="local/IROS"
DATASET_ROOT="/workspace/datasets/IROS/hexagon_2026.1.26_leftarm_next_eep"
TASK="hexagon"
RUN_NAME="IROS_dp_hexagon_200_next_fps10"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
# 将输出放到 outputs/<task>/ 下，便于按任务归档
OUTPUT_DIR="$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}"

###############################################
# 训练超参配置 (可根据资源微调)
###############################################

BATCH_SIZE=${BATCH_SIZE:-32}     # 每设备批大小
LOG_FREQ=${LOG_FREQ:-300}         # 日志频率（可用 env 覆盖）
# 降低 workers，可避免 /dev/shm / DataLoader worker 导致的 Bus error（可由环境变量覆盖）
NUM_WORKERS=${NUM_WORKERS:-16}
# 按 epoch 计算 steps/save_freq/eval_freq
EPOCHS_REQUESTED=${EPOCHS_REQUESTED:-400}

# Accelerate 配置
ACCELERATE_PRECISION=${ACCELERATE_PRECISION:-bf16}
PORT=${PORT:-29502}

# Diffusion 专用
NUM_TRAIN_TIMESTEPS=1000      # 训练噪声步数
NUM_INFERENCE_STEPS=50        # 推理去噪步数
BETA_SCHEDULE="squaredcos_cap_v2"
PARAMETERIZATION="epsilon"    # 预测噪声，对应 config 中的 prediction_type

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
echo "🚀 开始 Diffusion Policy 训练 (lerobot-train)"
echo "📁 输出目录: $OUTPUT_DIR"
echo "🧠 GPU_VISIBLE: ${CUDA_VISIBLE_DEVICES:-CPU}"
echo "🧾 total_frames=$TOTAL_FRAMES"
echo "🔧 epochs=$EPOCHS_REQUESTED steps_per_epoch=$STEPS_PER_EPOCH total_steps=$STEPS"
echo "📦 per_device_batch=$BATCH_SIZE global_batch=$GLOBAL_BATCH_SIZE world_size=$NUM_PROCESSES (accelerate)"
echo "💾 save_freq=$SAVE_FREQ 🔍 eval_freq=$EVAL_FREQ"
echo "🧪 num_train_timesteps=$NUM_TRAIN_TIMESTEPS"
echo "=============================================="

# 影响 DataLoader 预取与 CPU 线程，支持环境变量覆盖
# 建议在多进程 DataLoader 下将 OMP/MKL/BLAS 线程数设为 1，避免过度超订阅
export LERO_PREFETCH_FACTOR=${LERO_PREFETCH_FACTOR:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

# 静音：torchvision 视频解码弃用提示（会在多 worker 下刷屏）
# 仅过滤这一条，不影响其他 warning/错误。
TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi


# 可选：切换视频解码后端（支持：torchcodec, pyav, video_reader）
DATASET_VIDEO_BACKEND="torchcodec"

CMD=(
  "$(which accelerate)" launch \
    --num_processes "$NUM_PROCESSES" \
    --num_machines 1 \
    --dynamo_backend no \
    --mixed_precision "$ACCELERATE_PRECISION" \
    --main_process_port "$PORT" \
    "$(which lerobot-train)" \
    --policy.type=diffusion \
    --policy.repo_id="$DATASET_REPO_ID" \
    --policy.push_to_hub=false \
    --policy.input_features="$POLICY_INPUT_FEATURES_JSON" \
    --policy.output_features='{"action":{"type":"ACTION","shape":[8]}}' \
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
    --wandb.notes="run_${RUN_NAME}_${TIMESTAMP}"
)

# 如指定了解码后端，则附加参数
if [ -n "$DATASET_VIDEO_BACKEND" ]; then
  CMD+=( --dataset.video_backend="$DATASET_VIDEO_BACKEND" )
fi

# 如果启用了 resume，则将 resume 参数注入到命令里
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