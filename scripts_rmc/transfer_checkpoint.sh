#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./transfer_checkpoint.sh /workspace/lerobot/outputs/diffusion_training_20260114_155220/checkpoints/006990
#
# It will sync this checkpoint directory to the remote server, preserving
# the run name and checkpoint id in the path, e.g.:
#   /home/deeptouch/workspace/models/diffusion_training_20260114_155220/checkpoints/006990/

# ---- configurable defaults ----
REMOTE_USER=${REMOTE_USER:-"deeptouch"}
REMOTE_HOST=${REMOTE_HOST:-"192.168.1.159"}
REMOTE_BASE_DIR=${REMOTE_BASE_DIR:-"/home/deeptouch/workspace/models"}

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/local/checkpoint_dir" >&2
  exit 1
fi

LOCAL_CKPT_DIR="$1"

if [[ ! -d "$LOCAL_CKPT_DIR" ]]; then
  echo "Error: local checkpoint dir not found: $LOCAL_CKPT_DIR" >&2
  exit 1
fi

# Normalize path
LOCAL_CKPT_DIR="$(realpath "$LOCAL_CKPT_DIR")"

# Expect layout: .../outputs/<run_name>/checkpoints/<ckpt_id>
CKPT_ID="$(basename "$LOCAL_CKPT_DIR")"
CHECKPOINTS_DIR="$(dirname "$LOCAL_CKPT_DIR")"
RUN_DIR="$(dirname "$CHECKPOINTS_DIR")"
RUN_NAME="$(basename "$RUN_DIR")"

REMOTE_TARGET_DIR="$REMOTE_BASE_DIR/$RUN_NAME/checkpoints/$CKPT_ID"

echo "Local checkpoint dir : $LOCAL_CKPT_DIR"
echo "Remote target        : $REMOTE_USER@$REMOTE_HOST:$REMOTE_TARGET_DIR/"

read -r -p "Proceed with rsync? [y/N] " ans
case ${ans:-n} in
  y|Y) ;;
  *) echo "Aborted."; exit 0;;
esac

# Use --rsync-path to create parent dirs (including run/checkpoints/ckpt_id)
RSYNC_PATH="mkdir -p $REMOTE_TARGET_DIR && rsync"

rsync -avzP \
  --human-readable \
  --rsync-path="$RSYNC_PATH" \
  "$LOCAL_CKPT_DIR/" \
  "$REMOTE_USER@$REMOTE_HOST:$REMOTE_TARGET_DIR/"

echo "Done."
