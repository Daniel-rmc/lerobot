#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

GPU_REQUESTED_COUNT=1
SPECIFIC_GPU_ID=""
RESUME=false
RESUME_CONFIG=""
DATASET_ROOT_ARG=""
TASK_ARG=""
RUN_NAME_ARG=""
OUTPUT_DIR_ARG=""

for arg in "$@"; do
  case "$arg" in
    --gpu_id=*)
      SPECIFIC_GPU_ID="${arg#*=}"
      ;;
    --gpu_num=*)
      GPU_REQUESTED_COUNT="${arg#*=}"
      ;;
    --resume)
      RESUME=true
      ;;
    --resume=*)
      RESUME="${arg#*=}"
      ;;
    --config_path=*)
      RESUME_CONFIG="${arg#*=}"
      ;;
    --dataset_root=*)
      DATASET_ROOT_ARG="${arg#*=}"
      ;;
    --task=*)
      TASK_ARG="${arg#*=}"
      ;;
    --run_name=*)
      RUN_NAME_ARG="${arg#*=}"
      ;;
    --output_dir=*)
      OUTPUT_DIR_ARG="${arg#*=}"
      ;;
    --help|-h)
      cat <<'EOF'
Usage: train_retac_act_v2.sh [options]

Options:
  --gpu_id=IDS          Comma separated GPU ids, for example 0 or 0,1
  --gpu_num=N           Auto-pick N least-used GPUs when --gpu_id is not set
  --resume              Resume training from a saved train_config.json
  --resume=true|false   Explicitly enable or disable resume mode
  --config_path=PATH    Path to train_config.json for resume mode
  --dataset_root=PATH   Override dataset root
  --task=NAME           Override task name used in output path
  --run_name=NAME       Override run name
  --output_dir=PATH     Override output directory

Useful environment overrides:
  PYTHON_BIN                Python executable to use
  DATASET_REPO_ID           Dataset repo id
  DATASET_ROOT              Dataset root directory
  TASK                      Task name
  RUN_NAME                  Run name
  OUTPUT_DIR                Output directory
  VISUAL_CAMERAS_JSON       JSON array of visual camera keys
  TACTILE_CAMERAS_JSON      JSON array of tactile camera keys
  POLICY_INPUT_FEATURES_JSON Full override for policy input features JSON
  POLICY_OUTPUT_FEATURES_JSON Full override for policy output features JSON
  RENAMEMAP_JSON            Full override for rename_map JSON
  BATCH_SIZE                Per-process batch size
  NUM_WORKERS               Dataloader workers per process
  EPOCHS_REQUESTED          Number of epochs to convert into total steps
  CHUNK_SIZE                Action chunk size
  N_ACTION_STEPS            Action steps per inference call
  DIM_MODEL                 Transformer hidden size
  WANDB_ENABLE              true or false

Examples:
  ./train_retac_act_v2.sh --gpu_num=1
  DATASET_ROOT=/path/to/dataset ./train_retac_act_v2.sh --gpu_id=0
  TACTILE_CAMERAS_JSON='["observation.images.cam4","observation.images.cam5"]' ./train_retac_act_v2.sh
EOF
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 1
      ;;
  esac
done

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

DATASET_REPO_ID="${DATASET_REPO_ID:-local/IROS}"
DATASET_ROOT="${DATASET_ROOT_ARG:-${DATASET_ROOT:-/workspace/datasets/IROS/merged_2026.2.11_A3_leftarm_next_joint}}"
TASK="${TASK_ARG:-${TASK:-A3}}"
RUN_NAME="${RUN_NAME_ARG:-${RUN_NAME:-IROS_retac_act_v2_Joint_fps10}}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR_ARG:-${OUTPUT_DIR:-$REPO_ROOT/outputs/${TASK}/${RUN_NAME}_${TIMESTAMP}}}"

BATCH_SIZE="${BATCH_SIZE:-32}"
LOG_FREQ="${LOG_FREQ:-200}"
NUM_WORKERS="${NUM_WORKERS:-16}"
EPOCHS_REQUESTED="${EPOCHS_REQUESTED:-500}"
CHUNK_SIZE="${CHUNK_SIZE:-50}"
N_ACTION_STEPS="${N_ACTION_STEPS:-10}"
DIM_MODEL="${DIM_MODEL:-512}"
SAVE_EPOCH_INTERVAL="${SAVE_EPOCH_INTERVAL:-20}"
EVAL_EPOCH_INTERVAL="${EVAL_EPOCH_INTERVAL:-5}"
PORT="${PORT:-29506}"

STATE_DIM="${STATE_DIM:-7}"
ACTION_DIM="${ACTION_DIM:-8}"
IMAGE_CHANNELS="${IMAGE_CHANNELS:-3}"
IMAGE_HEIGHT="${IMAGE_HEIGHT:-480}"
IMAGE_WIDTH="${IMAGE_WIDTH:-640}"

VISUAL_CAMERAS_JSON="${VISUAL_CAMERAS_JSON:-[\"observation.images.cam0\",\"observation.images.cam1\",\"observation.images.cam3\"]}"
TACTILE_CAMERAS_JSON="${TACTILE_CAMERAS_JSON:-[\"observation.images.cam4\"]}"

POLICY_NORM_MAPPING_JSON="${POLICY_NORM_MAPPING_JSON:-{\"ACTION\":\"MEAN_STD\",\"STATE\":\"MEAN_STD\",\"VISUAL\":\"MEAN_STD\",\"TACTILE\":\"MEAN_STD\"}}"
DATASET_TOLERANCE_S="${DATASET_TOLERANCE_S:-0.00001}"
DATASET_VIDEO_BACKEND="${DATASET_VIDEO_BACKEND:-torchcodec}"

ADAPTIVE_FUSION="${ADAPTIVE_FUSION:-true}"
USE_MODALITY_RELIABILITY="${USE_MODALITY_RELIABILITY:-true}"
FUSION_GATE_HIDDEN_DIM="${FUSION_GATE_HIDDEN_DIM:-128}"
FUSION_NUM_HEADS="${FUSION_NUM_HEADS:-8}"
CONTRASTIVE_WEIGHT="${CONTRASTIVE_WEIGHT:-0.1}"
RECONSTRUCTION_WEIGHT="${RECONSTRUCTION_WEIGHT:-0.5}"
SPARSITY_WEIGHT="${SPARSITY_WEIGHT:-0.0}"

json_eval() {
  "$PYTHON_BIN" - "$@" <<'PY'
import json
import sys

mode = sys.argv[1]

if mode == "validate_cameras":
    visual = json.loads(sys.argv[2])
    tactile = json.loads(sys.argv[3])
    if not isinstance(visual, list) or not visual:
        raise SystemExit("VISUAL_CAMERAS_JSON must be a non-empty JSON array.")
    if not isinstance(tactile, list) or not tactile:
        raise SystemExit("TACTILE_CAMERAS_JSON must be a non-empty JSON array.")
    if len(set(visual)) != len(visual):
        raise SystemExit("VISUAL_CAMERAS_JSON contains duplicate keys.")
    if len(set(tactile)) != len(tactile):
        raise SystemExit("TACTILE_CAMERAS_JSON contains duplicate keys.")
    overlap = sorted(set(visual) & set(tactile))
    if overlap:
        raise SystemExit(f"Visual and tactile camera keys overlap: {overlap}")
    if any(not isinstance(x, str) or not x for x in visual + tactile):
        raise SystemExit("Camera keys must be non-empty strings.")
    print(tactile[0])
elif mode == "input_features":
    visual = json.loads(sys.argv[2])
    tactile = json.loads(sys.argv[3])
    c, h, w, state_dim = map(int, sys.argv[4:8])
    payload = {}
    shape = [c, h, w]
    for key in visual:
        payload[key] = {"type": "VISUAL", "shape": shape}
    for key in tactile:
        payload[key] = {"type": "TACTILE", "shape": shape}
    payload["observation.state"] = {"type": "STATE", "shape": [state_dim]}
    print(json.dumps(payload, separators=(",", ":")))
elif mode == "output_features":
    action_dim = int(sys.argv[2])
    payload = {"action": {"type": "ACTION", "shape": [action_dim]}}
    print(json.dumps(payload, separators=(",", ":")))
elif mode == "rename_map":
    visual = json.loads(sys.argv[2])
    tactile = json.loads(sys.argv[3])
    rename_map = {key: key for key in visual + tactile}
    rename_map["observation.state"] = "observation.state"
    print(json.dumps(rename_map, separators=(",", ":")))
elif mode == "validate_features":
    visual = json.loads(sys.argv[2])
    tactile = json.loads(sys.argv[3])
    input_features = json.loads(sys.argv[4])
    output_features = json.loads(sys.argv[5])
    rename_map = json.loads(sys.argv[6])

    for key in visual:
        if key not in input_features:
            raise SystemExit(f"Missing visual feature in POLICY_INPUT_FEATURES_JSON: {key}")
        if input_features[key].get("type") != "VISUAL":
            raise SystemExit(f"Feature {key} must be typed as VISUAL.")

    for key in tactile:
        if key not in input_features:
            raise SystemExit(f"Missing tactile feature in POLICY_INPUT_FEATURES_JSON: {key}")
        if input_features[key].get("type") != "TACTILE":
            raise SystemExit(f"Feature {key} must be typed as TACTILE.")

    if "observation.state" not in input_features:
        raise SystemExit("POLICY_INPUT_FEATURES_JSON must contain observation.state.")
    if input_features["observation.state"].get("type") != "STATE":
        raise SystemExit("observation.state must be typed as STATE.")
    if "action" not in output_features:
        raise SystemExit("POLICY_OUTPUT_FEATURES_JSON must contain action.")
    if output_features["action"].get("type") != "ACTION":
        raise SystemExit("action must be typed as ACTION.")
    if "observation.state" not in rename_map:
        raise SystemExit("RENAMEMAP_JSON must contain observation.state.")
    print("ok")
elif mode == "total_frames":
    with open(sys.argv[2], "r", encoding="utf-8") as f:
        payload = json.load(f)
    total_frames = int(payload.get("total_frames", 0))
    if total_frames <= 0:
        raise SystemExit("info.json does not contain a positive total_frames value.")
    print(total_frames)
elif mode == "module_check":
    __import__("torch")
    __import__("draccus")
    __import__("lerobot")
    print("ok")
else:
    raise SystemExit(f"Unsupported mode: {mode}")
PY
}

PRIMARY_TACTILE_CAMERA="$(json_eval validate_cameras "$VISUAL_CAMERAS_JSON" "$TACTILE_CAMERAS_JSON")"

POLICY_INPUT_FEATURES_JSON="${POLICY_INPUT_FEATURES_JSON:-$(json_eval input_features "$VISUAL_CAMERAS_JSON" "$TACTILE_CAMERAS_JSON" "$IMAGE_CHANNELS" "$IMAGE_HEIGHT" "$IMAGE_WIDTH" "$STATE_DIM")}"
POLICY_OUTPUT_FEATURES_JSON="${POLICY_OUTPUT_FEATURES_JSON:-$(json_eval output_features "$ACTION_DIM")}"
RENAMEMAP_JSON="${RENAMEMAP_JSON:-$(json_eval rename_map "$VISUAL_CAMERAS_JSON" "$TACTILE_CAMERAS_JSON")}"

json_eval validate_features \
  "$VISUAL_CAMERAS_JSON" \
  "$TACTILE_CAMERAS_JSON" \
  "$POLICY_INPUT_FEATURES_JSON" \
  "$POLICY_OUTPUT_FEATURES_JSON" \
  "$RENAMEMAP_JSON" >/dev/null

if [ -n "$SPECIFIC_GPU_ID" ]; then
  export CUDA_VISIBLE_DEVICES="$SPECIFIC_GPU_ID"
  NUM_PROCESSES="$(awk -F',' '{print NF}' <<<"$SPECIFIC_GPU_ID")"
else
  if command -v nvidia-smi >/dev/null 2>&1; then
    FREE_GPUS="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | \
      awk '{print NR-1, $1}' | sort -k2 -n | head -n"$GPU_REQUESTED_COUNT" | awk '{print $1}' | paste -sd, -)"
    if [ -n "$FREE_GPUS" ]; then
      export CUDA_VISIBLE_DEVICES="$FREE_GPUS"
      NUM_PROCESSES="$(awk -F',' '{print NF}' <<<"$FREE_GPUS")"
    else
      export CUDA_VISIBLE_DEVICES=""
      NUM_PROCESSES=1
    fi
  else
    export CUDA_VISIBLE_DEVICES=""
    NUM_PROCESSES=1
  fi
fi

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  DEVICE_LABEL="cpu"
  NUM_PROCESSES=1
else
  DEVICE_LABEL="$CUDA_VISIBLE_DEVICES"
fi

if [ "$NUM_PROCESSES" -gt 1 ]; then
  DISTRIBUTED_AVAILABLE="$("$PYTHON_BIN" - <<'PY'
import importlib.util
import sys
sys.stdout.write("1" if importlib.util.find_spec("torch") else "0")
PY
)"
  if [ "$DISTRIBUTED_AVAILABLE" != "1" ]; then
    echo "Multi-GPU launch requested, but torch is not importable from $PYTHON_BIN." >&2
    exit 1
  fi
fi

if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  if [ -z "$RESUME_CONFIG" ]; then
    echo "--resume requires --config_path=/path/to/train_config.json" >&2
    exit 1
  fi
  if [ ! -f "$RESUME_CONFIG" ]; then
    echo "Resume config does not exist: $RESUME_CONFIG" >&2
    exit 1
  fi
fi

if [ ! -d "$DATASET_ROOT" ]; then
  echo "Dataset root does not exist: $DATASET_ROOT" >&2
  exit 1
fi

INFO_JSON="${DATASET_ROOT%/}/meta/info.json"
STATS_JSON="${DATASET_ROOT%/}/meta/stats.json"
if [ ! -f "$INFO_JSON" ]; then
  echo "Missing dataset metadata file: $INFO_JSON" >&2
  exit 1
fi

TOTAL_FRAMES="${TOTAL_FRAMES_OVERRIDE:-$(json_eval total_frames "$INFO_JSON")}"
GLOBAL_BATCH_SIZE=$(( BATCH_SIZE * NUM_PROCESSES ))
STEPS_PER_EPOCH=$(( (TOTAL_FRAMES + GLOBAL_BATCH_SIZE - 1) / GLOBAL_BATCH_SIZE ))
STEPS=$(( EPOCHS_REQUESTED * STEPS_PER_EPOCH ))
SAVE_FREQ=$(( SAVE_EPOCH_INTERVAL * STEPS_PER_EPOCH ))
EVAL_FREQ=$(( EVAL_EPOCH_INTERVAL * STEPS_PER_EPOCH ))

json_eval module_check >/dev/null || {
  echo "Python environment check failed. Make sure torch, draccus, and project dependencies are installed." >&2
  exit 1
}

export LERO_PREFETCH_FACTOR="${LERO_PREFETCH_FACTOR:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TORCH_NUM_INTEROP_THREADS="${TORCH_NUM_INTEROP_THREADS:-1}"

TV_VIDEO_DEPRECATION_FILTER='ignore:The video decoding and encoding capabilities of torchvision are deprecated:UserWarning'
if [ -n "${PYTHONWARNINGS:-}" ]; then
  export PYTHONWARNINGS="${PYTHONWARNINGS},${TV_VIDEO_DEPRECATION_FILTER}"
else
  export PYTHONWARNINGS="${TV_VIDEO_DEPRECATION_FILTER}"
fi

TRAIN_ARGS=(
  -m lerobot.scripts.lerobot_train
  --policy.type=retac_act_v2
  --policy.repo_id="$DATASET_REPO_ID"
  --policy.push_to_hub=false
  --policy.input_features="$POLICY_INPUT_FEATURES_JSON"
  --policy.output_features="$POLICY_OUTPUT_FEATURES_JSON"
  --policy.normalization_mapping="$POLICY_NORM_MAPPING_JSON"
  --policy.dim_model="$DIM_MODEL"
  --policy.n_action_steps="$N_ACTION_STEPS"
  --policy.chunk_size="$CHUNK_SIZE"
  --policy.visual_cameras="$VISUAL_CAMERAS_JSON"
  --policy.tactile_camera="$PRIMARY_TACTILE_CAMERA"
  --policy.tactile_cameras="$TACTILE_CAMERAS_JSON"
  --policy.adaptive_fusion="$ADAPTIVE_FUSION"
  --policy.use_modality_reliability="$USE_MODALITY_RELIABILITY"
  --policy.fusion_gate_hidden_dim="$FUSION_GATE_HIDDEN_DIM"
  --policy.fusion_num_heads="$FUSION_NUM_HEADS"
  --policy.contrastive_weight="$CONTRASTIVE_WEIGHT"
  --policy.reconstruction_weight="$RECONSTRUCTION_WEIGHT"
  --policy.sparsity_weight="$SPARSITY_WEIGHT"
  --dataset.repo_id="$DATASET_REPO_ID"
  --dataset.root="$DATASET_ROOT"
  --dataset.tolerance_s="$DATASET_TOLERANCE_S"
  --rename_map="$RENAMEMAP_JSON"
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
  --wandb.disable_artifact=true
  --wandb.notes="${WANDB_NOTES:-ReTac_ACT_V2_${RUN_NAME}_${TIMESTAMP}}"
)

if [ -n "$DATASET_VIDEO_BACKEND" ]; then
  TRAIN_ARGS+=( --dataset.video_backend="$DATASET_VIDEO_BACKEND" )
fi

if [ "$RESUME" = true ] || [ "$RESUME" = "true" ]; then
  TRAIN_ARGS+=( --resume=true --config_path="$RESUME_CONFIG" )
fi

if [ "$NUM_PROCESSES" -gt 1 ]; then
  LAUNCH_CMD=(
    "$PYTHON_BIN"
    -m torch.distributed.run
    --standalone
    --nnodes=1
    --nproc_per_node="$NUM_PROCESSES"
    --master_port="$PORT"
  )
else
  LAUNCH_CMD=( "$PYTHON_BIN" )
fi

CMD=( "${LAUNCH_CMD[@]}" "${TRAIN_ARGS[@]}" )

echo "============================================================"
echo "Starting ReTac-ACT V2 training"
echo "repo_root        : $REPO_ROOT"
echo "python           : $PYTHON_BIN"
echo "device           : $DEVICE_LABEL"
echo "world_size       : $NUM_PROCESSES"
echo "dataset_root     : $DATASET_ROOT"
echo "stats_json       : $STATS_JSON"
echo "total_frames     : $TOTAL_FRAMES"
echo "run_name         : $RUN_NAME"
echo "task             : $TASK"
echo "output_dir       : $OUTPUT_DIR"
echo "batch_size       : $BATCH_SIZE"
echo "global_batch     : $GLOBAL_BATCH_SIZE"
echo "epochs           : $EPOCHS_REQUESTED"
echo "steps_per_epoch  : $STEPS_PER_EPOCH"
echo "total_steps      : $STEPS"
echo "chunk_size       : $CHUNK_SIZE"
echo "n_action_steps   : $N_ACTION_STEPS"
echo "dim_model        : $DIM_MODEL"
echo "visual_cameras   : $VISUAL_CAMERAS_JSON"
echo "tactile_cameras  : $TACTILE_CAMERAS_JSON"
if [ -f "$STATS_JSON" ]; then
  echo "stats_detected   : yes"
else
  echo "stats_detected   : no"
fi
echo "============================================================"

printf 'Command:'
printf ' %q' "${CMD[@]}"
echo

"${CMD[@]}"
