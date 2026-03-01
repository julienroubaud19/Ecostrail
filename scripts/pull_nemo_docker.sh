#!/usr/bin/env bash
# ============================================================
# Pull and validate the NeMo Framework Megatron Backend Docker image
# ============================================================

set -e

NEMO_IMAGE="nvcr.io/nvidia/nemo:25.01"
CACHE_DIR="/home/nvidia/nemo_cache"

echo "========================================"
echo "  Pulling NeMo Framework Docker Image"
echo "  Image: $NEMO_IMAGE"
echo "========================================"

mkdir -p "$CACHE_DIR"

docker pull "$NEMO_IMAGE"

echo ""
echo "Validating image with GPU access..."

docker run --rm \
    --gpus all \
    --shm-size=1g \
    "$NEMO_IMAGE" \
    python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        props = torch.cuda.get_device_properties(i)
        print(f'    Memory: {props.total_memory / 1024**3:.1f} GiB')
        print(f'    Compute: {props.major}.{props.minor}')
print('NeMo Docker validation: OK')
"

echo ""
echo "========================================"
echo "  NeMo image ready: $NEMO_IMAGE"
echo "  Cache dir: $CACHE_DIR"
echo "========================================"
