#!/bin/bash
# UV installation script with automatic CUDA detection
# Alternative to mamba - faster, reproducible, auto-detects GPU

set -e

echo "🚀 Installing SEAuAIS with UV..."

# Check if CPU-only mode is requested
CPU_ONLY=false
VENV_DIR=".venv"
GPU_LOCK_FILE="SEAuAIS_gpu.lock"
CPU_LOCK_FILE="SEAuAIS_cpu.lock"
LOCK_FILE="$GPU_LOCK_FILE"

if [[ "$1" == "--cpu-only" ]] || ! command -v nvidia-smi &> /dev/null; then
    CPU_ONLY=true
    LOCK_FILE="$CPU_LOCK_FILE"
    if [[ "$1" == "--cpu-only" ]]; then
        echo "💻 CPU-only mode explicitly requested (using $LOCK_FILE)"
    else
        echo "💻 No GPU detected, using CPU-only mode (using $LOCK_FILE)"
    fi
fi

# 1. Install all dependencies from pyproject.toml
echo "📦 Installing dependencies..."
# Create virtual environment first, then lock from that venv
echo "🏗️  Creating virtual environment..."
uv venv $VENV_DIR --prompt SEAuAIS

# Use the venv's python for locking/installing to ensure consistency
export UV_PYTHON="$VENV_DIR/bin/python"

if [[ "$CPU_ONLY" == "true" ]]; then
    if [ -f "$LOCK_FILE" ]; then
        echo "📋 Using existing CPU lock file $LOCK_FILE..."
        cp "$LOCK_FILE" uv.lock
        uv sync --frozen
    else
        echo "📋 Creating CPU lock file $LOCK_FILE from fresh sync..."
        uv sync
        cp uv.lock "$LOCK_FILE"
    fi
else
    if [ -f "$LOCK_FILE" ]; then
        echo "📋 Using existing lock file $LOCK_FILE..."
        cp "$LOCK_FILE" uv.lock
        uv sync --frozen
    else
        echo "📋 Creating lock file $LOCK_FILE from fresh sync..."
        uv sync
        cp uv.lock "$LOCK_FILE"
    fi
fi

# 2. Detect CUDA and install appropriate PyTorch (or force CPU)
echo "🔍 Detecting CUDA availability..."

# Remove lock file temporarily to allow uv add to resolve
rm -f uv.lock

if [[ "$CPU_ONLY" == "true" ]]; then
    echo "💻 CPU-only mode: Installing CPU-only PyTorch..."
    source $VENV_DIR/bin/activate && uv add torch torchvision --index-url https://download.pytorch.org/whl/cpu --frozen && uv lock && uv sync --frozen
elif command -v nvidia-smi &> /dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1,2)
    echo "✅ CUDA detected: $CUDA_VERSION"
    
    # Map CUDA version to PyTorch index
    CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}' | cut -d'.' -f1,2)
    echo "✅ CUDA detected: $CUDA_VERSION"
    
    # Map CUDA version to PyTorch index
    if [[ "$CUDA_VERSION" == "12.1" ]] || [[ "$CUDA_VERSION" == "12.2" ]] || [[ "$CUDA_VERSION" == "12.3" ]] || [[ "$CUDA_VERSION" == "12.4" ]]; then
        TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    elif [[ "$CUDA_VERSION" == "11.8" ]]; then
        TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    else
        echo "⚠️  CUDA $CUDA_VERSION detected but using CUDA 12.1 PyTorch (most compatible)"
        TORCH_INDEX="https://download.pytorch.org/whl/cu121"
    fi
    
    echo "📥 Installing PyTorch with CUDA support..."
    source $VENV_DIR/bin/activate && uv add torch torchvision --index-url $TORCH_INDEX --frozen && uv lock && uv sync --frozen
else
    echo "ℹ️  No CUDA detected, installing CPU-only PyTorch..."
    source $VENV_DIR/bin/activate && uv add torch torchvision --index-url https://download.pytorch.org/whl/cpu --frozen && uv lock && uv sync --frozen
fi

# Refresh lock file after the venv is fully populated (captures torch install)
echo "🧾 Updating lock file from environment..."
UV_PYTHON="$VENV_DIR/bin/python" uv lock
cp uv.lock "$LOCK_FILE"

echo "✨ Installation complete!"
echo ""
echo "📝 To activate the environment:"
echo "   source $VENV_DIR/bin/activate"
echo ""
if [[ "$CPU_ONLY" == "true" ]]; then
    echo "🔒 CPU lock file: $LOCK_FILE"
    echo "💡 CPU environment ready!"
else
    echo "🔒 GPU lock file: $LOCK_FILE"
    echo "💡 GPU environment ready!"
fi
