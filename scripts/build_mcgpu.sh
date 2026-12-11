#!/usr/bin/env bash
# Build MCGPU-PET from pinned upstream sources into external/MCGPU-PET/MCGPU-PET.x, for this machine's GPUs.
# The compiler flags are the upstream Makefile's; only the include paths and the GPU architectures differ
# (docs/mcgpu-build.md).
# nvcc, the host compiler and zlib come from the pixi environment (pyproject.toml): run it as `pixi run build-mcgpu`.
#
#   pixi run build-mcgpu                        # for every GPU model nvidia-smi lists
#   MCGPU_ARCH="61 75" pixi run build-mcgpu     # for these compute capabilities instead (no dot)
set -euo pipefail

MCGPU_URL="https://github.com/DIDSR/MCGPU-PET.git"
MCGPU_COMMIT="1ae73df2bd3c854fb12164244fdd07c5fc0ddf82"
SAMPLES_URL="https://github.com/NVIDIA/cuda-samples.git"
# For helper_cuda.h and helper_functions.h. Up to v12.4 they differ only in a table entry for Ada GPUs, which
# MCGPU-PET doesn't use, so v12.0 builds with any nvcc 12.
SAMPLES_TAG="v12.0"

# Compute capabilities to build for: 61 for a GTX 1080 Ti, 75 for a TITAN RTX.
if [ -z "${MCGPU_ARCH:-}" ]; then
    if ! command -v nvidia-smi > /dev/null; then
        echo "nvidia-smi not found: set MCGPU_ARCH, e.g. MCGPU_ARCH=61" >&2
        exit 1
    fi
    MCGPU_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d '.' | sort -u)"
fi
GENCODE_FLAGS=()
for arch in $MCGPU_ARCH; do
    if [[ ! "$arch" =~ ^[0-9]+$ ]]; then
        echo "MCGPU_ARCH holds compute capabilities without the dot, e.g. 61 or \"61 75\"; got '$arch'" >&2
        exit 1
    fi
    GENCODE_FLAGS+=("-gencode=arch=compute_${arch},code=sm_${arch}")
done
if [ ${#GENCODE_FLAGS[@]} -eq 0 ]; then
    echo "no GPU architecture to build for: set MCGPU_ARCH, e.g. MCGPU_ARCH=61" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXTERNAL_DIR="$REPO_ROOT/external"
mkdir -p "$EXTERNAL_DIR"

if [ ! -d "$EXTERNAL_DIR/MCGPU-PET" ]; then
    git clone "$MCGPU_URL" "$EXTERNAL_DIR/MCGPU-PET"
fi
git -C "$EXTERNAL_DIR/MCGPU-PET" checkout --quiet "$MCGPU_COMMIT"

if [ ! -d "$EXTERNAL_DIR/cuda-samples" ]; then
    git clone --depth 1 --branch "$SAMPLES_TAG" "$SAMPLES_URL" "$EXTERNAL_DIR/cuda-samples"
fi

# The 17 ready-made material files and upstream's converter (docs/materials.md).
MATERIALS_ZIP="$EXTERNAL_DIR/MCGPU-PET/sample_simulation/materials/other_materials_ICRP110_5-515keV__MCGPU-PET.zip"
mkdir -p "$EXTERNAL_DIR/mcgpu-materials"
python -m zipfile -e "$MATERIALS_ZIP" "$EXTERNAL_DIR/mcgpu-materials"
echo "Unpacked materials into $EXTERNAL_DIR/mcgpu-materials"

echo "Using $(command -v nvcc): $(nvcc --version | tail -1)"
echo "Host compiler: $(${CXX:-g++} --version | head -1)"
echo "Building for compute capabilities: $(echo $MCGPU_ARCH)"
cd "$EXTERNAL_DIR/MCGPU-PET"
nvcc -DUSING_CUDA -O3 -use_fast_math -m64 \
    "${GENCODE_FLAGS[@]}" \
    -I. -I"$EXTERNAL_DIR/cuda-samples/Common" \
    MCGPU-PET.cu -o MCGPU-PET.x \
    -lcudart -lm -lz
echo "Built $EXTERNAL_DIR/MCGPU-PET/MCGPU-PET.x"
