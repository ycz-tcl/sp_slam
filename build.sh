#!/bin/bash
# SP-SLAM3 Build Script for Ubuntu 20.04 / 22.04
# Usage: bash build.sh [--no-cuda] [--libtorch-path /path/to/libtorch]
#
# Prerequisites for GPU support:
#   NVIDIA driver + CUDA toolkit must be installed before running this script.
#   Recommended: CUDA 11.8 or 12.x (12.8+ required for RTX 50 / Blackwell GPUs)
#   See: https://developer.nvidia.com/cuda-downloads

set -e

# CMake >= 4 removed compatibility with cmake_minimum_required(VERSION < 3.5),
# which Thirdparty DBoW3 (2.8), g2o (2.6) and Sophus (3.4) still declare.
# Setting this env var makes CMake 4.x accept them; it is ignored by CMake 3.x.
export CMAKE_POLICY_VERSION_MINIMUM=3.5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NPROC=$(nproc)
USE_CUDA=ON
LIBTORCH_DIR=""
LIBTORCH_DEFAULT_PATH="/usr/local/libtorch"

# ─── Argument parsing ────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case $1 in
    --no-cuda)
      USE_CUDA=OFF
      shift ;;
    --libtorch-path=*)
      LIBTORCH_DIR="${1#*=}"
      shift ;;
    --libtorch-path)
      LIBTORCH_DIR="$2"
      shift 2 ;;
    *)
      echo "Unknown argument: $1"
      echo "Usage: bash build.sh [--no-cuda] [--libtorch-path /path/to/libtorch]"
      exit 1 ;;
  esac
done

echo "============================================================"
echo "  SP-SLAM3 Build Script — Ubuntu 20.04 / 22.04"
echo "  CUDA: $USE_CUDA"
echo "============================================================"

# ─── CUDA pre-check ──────────────────────────────────────────────────────────
if [ "$USE_CUDA" = "ON" ]; then
  if ! command -v nvcc &>/dev/null; then
    echo ""
    echo "WARNING: --no-cuda not set but 'nvcc' not found."
    echo "  If you want GPU support, install the CUDA toolkit first:"
    echo "  https://developer.nvidia.com/cuda-downloads"
    echo "  Continuing with CPU-only build. Pass --no-cuda to silence this warning."
    USE_CUDA=OFF
  fi
fi

# ─── GPU detection (for LibTorch selection) ──────────────────────────────────
GPU_COMPUTE_CAP=""
GPU_IS_BLACKWELL=0
if command -v nvidia-smi &>/dev/null; then
  GPU_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
fi
if [ -n "$GPU_COMPUTE_CAP" ] && [ "$(echo "$GPU_COMPUTE_CAP" | cut -d. -f1)" -ge 10 ] 2>/dev/null; then
  GPU_IS_BLACKWELL=1
fi

# ─── 1. System dependencies ──────────────────────────────────────────────────
echo ""
echo "[1/6] Installing system dependencies..."

sudo apt-get update -qq
sudo apt-get install -y \
    build-essential \
    cmake \
    git \
    pkg-config \
    wget \
    unzip \
    libssl-dev \
    libeigen3-dev \
    libboost-all-dev \
    libopencv-dev \
    libgtk-3-dev \
    libgl1-mesa-dev \
    libglew-dev \
    libpython3-dev \
    python3-numpy \
    libwayland-dev \
    libxkbcommon-dev \
    wayland-protocols \
    libegl1-mesa-dev \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev

# ─── 2. Pangolin ─────────────────────────────────────────────────────────────
echo ""
echo "[2/6] Checking Pangolin..."

if ! pkg-config --exists pangolin 2>/dev/null && \
   [ ! -f /usr/local/lib/cmake/Pangolin/PangolinConfig.cmake ] && \
   [ ! -f /usr/local/share/Pangolin/PangolinConfig.cmake ]; then
  echo "  Pangolin not found — building from source..."
  PANGOLIN_SRC="/tmp/Pangolin"
  if [ ! -d "$PANGOLIN_SRC" ]; then
    git clone --depth=1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git "$PANGOLIN_SRC"
  fi
  # Pangolin v0.6 uses std::numeric_limits without #include <limits> in many
  # files (debayer.cpp, display.cpp, widgets.cpp, ...). GCC 11 (Ubuntu 22.04)
  # no longer provides the transitive include, so add it where missing.
  grep -rl --include='*.cpp' --include='*.h' 'numeric_limits' \
      "$PANGOLIN_SRC/src" "$PANGOLIN_SRC/include" 2>/dev/null | while read -r f; do
    grep -q '#include <limits>' "$f" || sed -i '1i #include <limits>' "$f"
  done
  mkdir -p "$PANGOLIN_SRC/build"
  cd "$PANGOLIN_SRC/build"
  cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF
  make -j"$NPROC"
  sudo make install
  sudo ldconfig
  cd "$SCRIPT_DIR"
  echo "  Pangolin installed."
else
  echo "  Pangolin already installed, skipping."
fi

# ─── 3. LibTorch ─────────────────────────────────────────────────────────────
echo ""
echo "[3/6] Checking LibTorch..."

# Prefer user-supplied path, then default install path
if [ -n "$LIBTORCH_DIR" ]; then
  TORCH_CMAKE_PATH="$LIBTORCH_DIR/share/cmake/Torch"
elif [ -d "$LIBTORCH_DEFAULT_PATH/share/cmake/Torch" ]; then
  # Blackwell GPUs (RTX 50, sm_100/sm_120) only have kernels in cu128 builds of
  # LibTorch >= 2.7; older builds fail at runtime with "no kernel image is
  # available for execution on the device".
  if [ "$GPU_IS_BLACKWELL" = "1" ] && [ "$USE_CUDA" = "ON" ]; then
    INSTALLED_VER=$(grep -oP 'PACKAGE_VERSION "\K[0-9]+\.[0-9]+' \
      "$LIBTORCH_DEFAULT_PATH/share/cmake/Torch/TorchConfigVersion.cmake" 2>/dev/null || echo "0.0")
    INSTALLED_MAJOR=$(echo "$INSTALLED_VER" | cut -d. -f1)
    INSTALLED_MINOR=$(echo "$INSTALLED_VER" | cut -d. -f2)
    if [ "$INSTALLED_MAJOR" -lt 2 ] || \
       { [ "$INSTALLED_MAJOR" -eq 2 ] && [ "$INSTALLED_MINOR" -lt 7 ]; }; then
      echo "ERROR: GPU is compute capability $GPU_COMPUTE_CAP (Blackwell), which needs"
      echo "  LibTorch >= 2.7 (cu128). The installed LibTorch at $LIBTORCH_DEFAULT_PATH"
      echo "  is $INSTALLED_VER and cannot run CUDA on this GPU."
      echo "  Fix: sudo rm -rf $LIBTORCH_DEFAULT_PATH && bash build.sh"
      exit 1
    fi
  fi
  TORCH_CMAKE_PATH="$LIBTORCH_DEFAULT_PATH/share/cmake/Torch"
  echo "  LibTorch found at $LIBTORCH_DEFAULT_PATH, skipping download."
else
  echo "  LibTorch not found — downloading (~2 GB)..."

  if [ "$USE_CUDA" = "ON" ]; then
    CUDA_VER=$(nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
    CUDA_MAJOR=$(echo "$CUDA_VER" | cut -d. -f1)
    CUDA_MINOR=$(echo "$CUDA_VER" | cut -d. -f2)
    echo "  Detected CUDA $CUDA_VER"

    if [ "$GPU_IS_BLACKWELL" = "1" ]; then
      # RTX 50 series (sm_120): only cu128 LibTorch >= 2.7 ships Blackwell
      # kernels; the cu121 build contains neither sm_120 SASS nor PTX fallback.
      if [ "$CUDA_MAJOR" -lt 12 ] || { [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -lt 8 ]; }; then
        echo "ERROR: GPU is compute capability $GPU_COMPUTE_CAP (Blackwell), which needs CUDA >= 12.8."
        echo "  Install the CUDA 12.8 toolkit, or build with --no-cuda."
        exit 1
      fi
      TORCH_URL="https://download.pytorch.org/libtorch/cu128/libtorch-cxx11-abi-shared-with-deps-2.7.1%2Bcu128.zip"
    elif [ "$CUDA_MAJOR" -ge 12 ]; then
      TORCH_URL="https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcu121.zip"
    elif [ "$CUDA_MAJOR" -eq 11 ] && [ "$CUDA_MINOR" -ge 8 ]; then
      TORCH_URL="https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcu118.zip"
    else
      TORCH_URL="https://download.pytorch.org/libtorch/cu117/libtorch-cxx11-abi-shared-with-deps-2.0.1%2Bcu117.zip"
    fi
  else
    echo "  Using CPU-only LibTorch."
    TORCH_URL="https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.2.2%2Bcpu.zip"
  fi

  wget --show-progress -O /tmp/libtorch.zip "$TORCH_URL"
  sudo unzip -q /tmp/libtorch.zip -d /tmp/libtorch_extract/
  sudo mv /tmp/libtorch_extract/libtorch "$LIBTORCH_DEFAULT_PATH"
  sudo rm -rf /tmp/libtorch_extract /tmp/libtorch.zip

  # Register libtorch with the dynamic linker
  echo "$LIBTORCH_DEFAULT_PATH/lib" | sudo tee /etc/ld.so.conf.d/libtorch.conf > /dev/null
  sudo ldconfig

  TORCH_CMAKE_PATH="$LIBTORCH_DEFAULT_PATH/share/cmake/Torch"
  echo "  LibTorch installed at $LIBTORCH_DEFAULT_PATH"
fi

# ─── 4. Sophus ───────────────────────────────────────────────────────────────
echo ""
echo "[4/6] Building Sophus..."

SOPHUS_BUILD="$SCRIPT_DIR/Thirdparty/Sophus/build"
if [ ! -f /usr/local/lib/cmake/Sophus/SophusConfig.cmake ] && \
   [ ! -f /usr/local/share/sophus/cmake/SophusConfig.cmake ]; then
  mkdir -p "$SOPHUS_BUILD"
  cd "$SOPHUS_BUILD"
  cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SOPHUS_TESTS=OFF -DBUILD_SOPHUS_EXAMPLES=OFF
  make -j"$NPROC"
  sudo make install
  cd "$SCRIPT_DIR"
  echo "  Sophus installed."
else
  echo "  Sophus already installed, skipping."
fi

# ─── 5. Thirdparty libraries (DBoW3, g2o) ───────────────────────────────────
echo ""
echo "[5/6] Building DBoW3 and g2o..."

# DBoW3
DBOW3_BUILD="$SCRIPT_DIR/Thirdparty/DBoW3/build"
mkdir -p "$DBOW3_BUILD"
cd "$DBOW3_BUILD"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j3   # intentionally limited to avoid linker OOM on small machines
cd "$SCRIPT_DIR"

# g2o
G2O_BUILD="$SCRIPT_DIR/Thirdparty/g2o/build"
mkdir -p "$G2O_BUILD"
cd "$G2O_BUILD"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$NPROC"
cd "$SCRIPT_DIR"

# ─── 6. SP-SLAM3 ─────────────────────────────────────────────────────────────
echo ""
echo "[6/6] Building SP-SLAM3..."

SLAM_BUILD="$SCRIPT_DIR/build"
mkdir -p "$SLAM_BUILD"
cd "$SLAM_BUILD"
cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA="$USE_CUDA" \
  -DTorch_DIR="$TORCH_CMAKE_PATH"
make -j"$NPROC"
cd "$SCRIPT_DIR"

echo ""
echo "============================================================"
echo "  Build completed successfully!"
echo ""
echo "  Binaries:"
echo "    Examples/Monocular/mono_euroc"
echo "    Examples/Monocular/mono_webcam"
echo "    Examples/Monocular/mono_live"
echo "    Examples/Monocular/mono_teknofest"
echo "    Examples/RGBD-D435i/rgbd_D435i   (built only when librealsense2 SDK is found)"
echo ""
echo "  Usage examples:"
echo "    ./Examples/Monocular/mono_euroc \\"
echo "      Vocabulary/superpoint_voc.bin \\"
echo "      Examples/Monocular/EuRoC.yaml \\"
echo "      /path/to/MH_01_easy"
echo ""
echo "    ./Examples/RGBD-D435i/rgbd_D435i    # no arguments needed"
echo ""
echo "  Tip: convert the vocabulary to binary once for 0.06 s loading"
echo "    ./tools/convert_vocab Vocabulary/superpoint_voc.yml.gz Vocabulary/superpoint_voc.bin"
echo "============================================================"
