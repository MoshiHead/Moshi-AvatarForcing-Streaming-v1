#!/bin/bash
# startup.sh — Launch the Moshi Avatar Streaming Server on RunPod (port 7865)
set -e

WORKSPACE="${WORKSPACE:-/workspace/Moshi-AvatarForcing-bridge-v4}"
cd "$WORKSPACE"

export PYTHONPATH="$WORKSPACE:$WORKSPACE/moshi-inference:$WORKSPACE/moshi-wav2vec-bridge:$WORKSPACE/AvatarForcing-inference:$PYTHONPATH"

BRIDGE_CKPT="${BRIDGE_CKPT:-$WORKSPACE/checkpoints/bridge_best.pt}"
AF_CKPT="${AF_CKPT:-$WORKSPACE/checkpoints/model.pt}"
AF_CONFIG="${AF_CONFIG:-$WORKSPACE/AvatarForcing-inference/configs/avatarforcing.yaml}"
TEACHER_LEN="${TEACHER_LEN:-80}"
PORT="${PORT:-7865}"
DEVICE="${DEVICE:-cuda}"

echo "============================================"
echo "  Moshi Avatar Streaming Server"
echo "  Port      : $PORT"
echo "  Device    : $DEVICE"
echo "  Bridge    : $BRIDGE_CKPT"
echo "  AF ckpt   : $AF_CKPT"
echo "  teacher_len: $TEACHER_LEN"
echo "============================================"

python -m streaming_server.server \
  --bridge-ckpt  "$BRIDGE_CKPT"  \
  --af-ckpt      "$AF_CKPT"      \
  --af-config    "$AF_CONFIG"    \
  --teacher-len  "$TEACHER_LEN"  \
  --device       "$DEVICE"       \
  --port         "$PORT"
