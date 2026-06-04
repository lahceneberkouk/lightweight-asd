#!/bin/bash
# ===================================================================
# Automated Setup Script for CachyOS + RTX 4060
# ===================================================================
# This script automates the entire installation process.
# Run it after cloning/extracting the lightweight-asd repository.
#
# USAGE:
#   chmod +x setup_cachyos.sh
#   bash setup_cachyos.sh
#
# WHAT IT DOES:
#   1. Checks system (GPU, CUDA, OS)
#   2. Installs system dependencies via pacman
#   3. Installs Miniconda (if not present)
#   4. Creates conda environment 'asd' with Python 3.9
#   5. Installs PyTorch with CUDA 12.4
#   6. Installs all Python dependencies
#   7. Verifies installation
#   8. Creates data directory structure
#
# REQUIREMENTS:
#   - CachyOS (or Arch-based Linux)
#   - NVIDIA GPU (tested on RTX 4060)
#   - Internet connection
#   - ~10GB free disk space (for env + packages)
#
# NOTE: This script does NOT download the dataset. Run separately:
#   python scripts/download_ava.py --output_dir ./data/ava --download_annotations
# ===================================================================

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="lightweight-asd"
CONDA_ENV_NAME="asd"
PYTHON_VERSION="3.9"
PYTORCH_VERSION="2.4.0"
CUDA_VERSION="cu124"

# ===================================================================
# Helper Functions
# ===================================================================

print_header() {
    echo ""
    echo "==================================================================="
    echo -e "${BLUE}$1${NC}"
    echo "==================================================================="
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "  ${BLUE}ℹ${NC} $1"
}

command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# ===================================================================
# Step 0: System Check
# ===================================================================

print_header "Step 0/8: System Check"

# Check OS
if [ -f /etc/os-release ]; then
    OS_NAME=$(grep ^NAME= /etc/os-release | cut -d'"' -f2)
    OS_ID=$(grep ^ID= /etc/os-release | cut -d'=' -f2)
    print_info "Detected OS: $OS_NAME"
    
    if [[ "$OS_ID" != "cachyos" && "$OS_ID" != "arch" && "$OS_ID" != "manjaro" ]]; then
        print_warning "This script is designed for Arch-based distros (CachyOS, Arch, Manjaro)"
        print_warning "Detected: $OS_NAME"
        read -p "Continue anyway? (y/N) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
else
    print_error "Cannot detect OS"
    exit 1
fi

# Check GPU
if command_exists nvidia-smi; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "Unknown")
    print_success "NVIDIA GPU detected: $GPU_INFO"
    
    # Check CUDA version
    CUDA_VER=$(nvidia-smi | grep "CUDA Version" | sed 's/.*CUDA Version: \([0-9.]*\).*/\1/')
    print_info "CUDA Version: $CUDA_VER"
else
    print_warning "nvidia-smi not found. No NVIDIA GPU detected or drivers not installed."
    print_warning "Training will fall back to CPU (very slow)."
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Check RAM
TOTAL_RAM_KB=$(grep MemTotal /proc/meminfo | awk '{print $2}')
TOTAL_RAM_GB=$((TOTAL_RAM_KB / 1024 / 1024))
print_info "Total RAM: ${TOTAL_RAM_GB}GB"

if [ $TOTAL_RAM_GB -lt 16 ]; then
    print_warning "Less than 16GB RAM detected (${TOTAL_RAM_GB}GB). Training may be slow."
fi

print_success "System check complete"

# ===================================================================
# Step 1: System Dependencies
# ===================================================================

print_header "Step 1/8: Installing System Dependencies"

PACMAN_PACKAGES="base-devel git wget curl ffmpeg"

print_info "Installing: $PACMAN_PACKAGES"
print_info "You may be asked for your sudo password..."

sudo pacman -S --needed --noconfirm $PACMAN_PACKAGES

print_success "System dependencies installed"

# Verify ffmpeg
if command_exists ffmpeg; then
    FFVER=$(ffmpeg -version 2>/dev/null | head -1)
    print_success "ffmpeg: $FFVER"
else
    print_error "ffmpeg installation failed"
    exit 1
fi

# ===================================================================
# Step 2: Install Miniconda
# ===================================================================

print_header "Step 2/8: Installing Miniconda"

if command_exists conda; then
    CONDA_VER=$(conda --version)
    print_success "Conda already installed: $CONDA_VER"
else
    print_info "Miniconda not found. Installing..."
    
    MINICONDA_INSTALLER="Miniconda3-latest-Linux-x86_64.sh"
    
    # Download
    cd ~
    if [ ! -f "$MINICONDA_INSTALLER" ]; then
        print_info "Downloading Miniconda..."
        wget -q --show-progress https://repo.anaconda.com/miniconda/$MINICONDA_INSTALLER
    else
        print_info "Installer already downloaded"
    fi
    
    # Install
    print_info "Running Miniconda installer..."
    bash $MINICONDA_INSTALLER -b -p $HOME/miniconda3
    
    # Initialize for bash
    $HOME/miniconda3/bin/conda init bash
    
    # Also init for fish if fish is installed
    if command_exists fish; then
        print_info "Initializing conda for fish shell..."
        $HOME/miniconda3/bin/conda init fish
    fi
    
    # Source the updated config
    export PATH="$HOME/miniconda3/bin:$PATH"
    eval "$($HOME/miniconda3/bin/conda shell.bash hook)"
    
    print_success "Miniconda installed"
fi

# Make sure conda is available
export PATH="$HOME/miniconda3/bin:$PATH"
source $HOME/miniconda3/etc/profile.d/conda.sh 2>/dev/null || true

# ===================================================================
# Step 3: Create Conda Environment
# ===================================================================

print_header "Step 3/8: Creating Conda Environment '$CONDA_ENV_NAME'"

# Check if environment already exists
if conda env list | grep -q "^${CONDA_ENV_NAME} "; then
    print_warning "Environment '$CONDA_ENV_NAME' already exists"
    read -p "Remove and recreate? (y/N) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        conda env remove -n $CONDA_ENV_NAME -y
        conda create -n $CONDA_ENV_NAME python=$PYTHON_VERSION -y
    else
        print_info "Using existing environment"
    fi
else
    print_info "Creating new conda environment..."
    conda create -n $CONDA_ENV_NAME python=$PYTHON_VERSION -y
fi

# Activate environment
conda activate $CONDA_ENV_NAME

# Verify
PYTHON_VER=$(python --version)
CONDA_PREFIX_VAL=$CONDA_PREFIX
print_success "Environment activated: $PYTHON_VER"
print_info "Location: $CONDA_PREFIX_VAL"

# ===================================================================
# Step 4: Install Python Packages
# ===================================================================

print_header "Step 4/8: Installing Python Packages"

# 4.1: PyTorch with CUDA 12.4
print_info "Installing PyTorch ${PYTORCH_VERSION} with CUDA 12.4..."
pip install --no-cache-dir torch==${PYTORCH_VERSION} torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/${CUDA_VERSION}

# Verify PyTorch
print_info "Verifying PyTorch installation..."
python -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  CUDA version: {torch.version.cuda}')
    print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('  WARNING: CUDA not available - will use CPU')
"

# 4.2: Install from requirements.txt
print_info "Installing remaining dependencies..."
cd "$SCRIPT_DIR"
pip install --no-cache-dir -r requirements.txt

print_success "All Python packages installed"

# ===================================================================
# Step 5: Verify Installation
# ===================================================================

print_header "Step 5/8: Verifying Installation"

python -c "
import sys

def check_import(module_name, package_name=None):
    try:
        __import__(module_name)
        print(f'  ✓ {package_name or module_name}')
        return True
    except ImportError as e:
        print(f'  ✗ {package_name or module_name}: {e}')
        return False

print('Checking imports...')
all_ok = True
all_ok &= check_import('torch', 'PyTorch')
all_ok &= check_import('torchvision')
all_ok &= check_import('torchaudio')
all_ok &= check_import('timm')
all_ok &= check_import('cv2', 'OpenCV')
all_ok &= check_import('facenet_pytorch', 'facenet-pytorch')
all_ok &= check_import('numpy')
all_ok &= check_import('pandas')
all_ok &= check_import('sklearn', 'scikit-learn')
all_ok &= check_import('scipy')
all_ok &= check_import('matplotlib')
all_ok &= check_import('tqdm')
all_ok &= check_import('PIL', 'Pillow')
all_ok &= check_import('tensorboard')

import torch
print(f'\nPyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

if all_ok:
    print('\n✓ All imports successful!')
    sys.exit(0)
else:
    print('\n✗ Some imports failed')
    sys.exit(1)
"

if [ $? -eq 0 ]; then
    print_success "Verification passed"
else
    print_error "Verification failed - some packages are missing"
    exit 1
fi

# ===================================================================
# Step 6: Create Data Directory Structure
# ===================================================================

print_header "Step 6/8: Creating Data Directory Structure"

cd "$SCRIPT_DIR"
mkdir -p data/ava/{annotations,videos,face_crops,audio,pretrained}
mkdir -p checkpoints logs results

print_success "Directory structure created"
print_info "Layout:"
print_info "  data/ava/annotations/  <- CSV annotation files"
print_info "  data/ava/videos/       <- Raw video files (mp4)"
print_info "  data/ava/face_crops/   <- Extracted face images"
print_info "  data/ava/audio/        <- Extracted audio (wav)"
print_info "  checkpoints/           <- Model checkpoints"
print_info "  logs/                  <- Training logs"
print_info "  results/               <- Evaluation results"

# ===================================================================
# Step 7: Final Summary
# ===================================================================

print_header "Step 7/8: Setup Complete!"

print_success "All dependencies installed and verified"

echo ""
echo -e "${GREEN}===================================================================${NC}"
echo -e "${GREEN}                    SETUP COMPLETE                                 ${NC}"
echo -e "${GREEN}===================================================================${NC}"
echo ""
echo -e "${BLUE}System:${NC}"
echo "  OS: $OS_NAME"
echo "  GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  CUDA: $(nvidia-smi 2>/dev/null | grep 'CUDA Version' | sed 's/.*CUDA Version: \([0-9.]*\).*/\1/' || echo 'N/A')"
echo "  RAM: ${TOTAL_RAM_GB}GB"
echo ""
echo -e "${BLUE}Environment:${NC}"
echo "  Conda env: $CONDA_ENV_NAME"
echo "  Python: $(python --version)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "  CUDA: $(python -c 'import torch; print(torch.cuda.is_available())' | grep -q 'True' && echo 'Available' || echo 'Not available')"
echo ""
echo -e "${BLUE}Project:${NC}"
echo "  Location: $SCRIPT_DIR"
echo "  Data dir: $SCRIPT_DIR/data/ava"
echo ""
echo -e "${YELLOW}NEXT STEPS:${NC}"
echo ""
echo -e "  ${GREEN}1. Activate environment (every new terminal):${NC}"
echo -e "     ${YELLOW}conda activate asd${NC}"
echo ""
echo -e "  ${GREEN}2. Download dataset:${NC}"
echo -e "     ${YELLOW}python scripts/download_ava.py --output_dir ./data/ava --all${NC}"
echo -e "     Or get pre-extracted features from:"
echo -e "     https://github.com/TaoRuijie/TalkNet-ASD"
echo ""
echo -e "  ${GREEN}3. Start training:${NC}"
echo -e "     ${YELLOW}python train.py --data_dir ./data/ava --epochs 30 --batch_size 16 --use_amp${NC}"
echo ""
echo -e "  ${GREEN}4. Read the full guide:${NC}"
echo -e "     ${YELLOW}cat STEP_BY_STEP_GUIDE.md${NC}"
echo ""
echo -e "${GREEN}===================================================================${NC}"

# ===================================================================
# Step 8: Optional - Download Annotations Now
# ===================================================================

print_header "Step 8/8: Optional - Download Annotations"

read -p "Download AVA-ActiveSpeaker annotations now? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    conda activate $CONDA_ENV_NAME
    cd "$SCRIPT_DIR"
    python scripts/download_ava.py --output_dir ./data/ava --download_annotations
    print_success "Annotations downloaded"
else
    print_info "Skipping annotation download. Run later with:"
    print_info "  python scripts/download_ava.py --output_dir ./data/ava --download_annotations"
fi

echo ""
print_success "All done! Happy training!"
