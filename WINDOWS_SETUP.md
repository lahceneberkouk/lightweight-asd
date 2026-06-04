# Windows Setup Guide for LightweightTalkNet

This guide provides detailed step-by-step instructions for setting up and running the LightweightTalkNet project on **Windows 10/11**.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Step 1: Install Python](#step-1-install-python)
3. [Step 2: Install CUDA and cuDNN](#step-2-install-cuda-and-cudnn)
4. [Step 3: Install Miniconda](#step-3-install-miniconda)
5. [Step 4: Create Conda Environment](#step-4-create-conda-environment)
6. [Step 5: Install PyTorch with CUDA](#step-5-install-pytorch-with-cuda)
7. [Step 6: Install Project Dependencies](#step-6-install-project-dependencies)
8. [Step 7: Install FFmpeg](#step-7-install-ffmpeg)
9. [Step 8: Download the Project](#step-8-download-the-project)
10. [Step 9: Prepare the Dataset](#step-9-prepare-the-dataset)
11. [Step 10: Verify Installation](#step-10-verify-installation)
12. [Running Training](#running-training)
13. [Running Evaluation](#running-evaluation)
14. [Running Demo](#running-demo)
15. [Troubleshooting](#troubleshooting)

---

## Prerequisites

Before starting, ensure your system meets the following requirements:

| Component | Minimum Requirement |
|-----------|-------------------|
| OS | Windows 10 (64-bit) version 1909 or later / Windows 11 |
| GPU | NVIDIA GPU with Compute Capability >= 7.0 (RTX 20 series or newer) |
| GPU VRAM | 4GB minimum (8GB recommended for training) |
| System RAM | 16GB |
| Disk Space | 100GB free (for dataset and models) |
| Internet | Required for downloading dependencies and dataset |

**To check your GPU:**
```powershell
# Open PowerShell and run:
nvidia-smi
```

You should see output showing your GPU name, driver version, and CUDA version. Note the **CUDA Version** in the top right.

---

## Step 1: Install Python

While we will use Conda for the project environment, you need a base Python installation first.

1. Download Python 3.9 from: https://www.python.org/downloads/release/python-3913/
2. Run the installer **as Administrator**
3. **IMPORTANT**: Check the box "**Add Python 3.9 to PATH**" at the bottom of the installer
4. Click "Install Now"
5. Verify installation:
```powershell
python --version
# Should show: Python 3.9.x
```

---

## Step 2: Install CUDA and cuDNN

### 2.1 Install NVIDIA GPU Driver

1. Download the latest driver from: https://www.nvidia.com/Download/index.aspx
2. Select your GPU model and OS (Windows 11 / Windows 10 64-bit)
3. Download and install the driver
4. Restart your computer
5. Verify:
```powershell
nvidia-smi
```

### 2.2 Install CUDA Toolkit 12.4

1. Download CUDA 12.4 from: https://developer.nvidia.com/cuda-12-4-0-download-archive
2. Select:
   - Operating System: **Windows**
   - Architecture: **x86_64**
   - Version: **10** or **11** (match your Windows version)
   - Installer Type: **exe (local)**
3. Download the installer (about 3GB)
4. Run the installer **as Administrator**
5. Choose "**Express (Recommended)**" installation
6. Wait for installation to complete (this may take 10-20 minutes)
7. Verify CUDA installation:
```powershell
nvcc --version
# Should show: Cuda compilation tools, release 12.4
```

If `nvcc` is not found, add CUDA to your PATH:
```powershell
# Add to System Environment Variables:
# Variable name: CUDA_PATH
# Variable value: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4
```

### 2.3 Install cuDNN 8.9

1. Create an NVIDIA developer account at: https://developer.nvidia.com/cudnn
2. Download cuDNN 8.9 for CUDA 12.x from: https://developer.nvidia.com/cudnn-downloads
3. Select:
   - Operating System: **Windows**
   - Version: **CUDA 12.x**
4. Download the ZIP archive
5. Extract the ZIP file
6. Copy the extracted files to your CUDA installation directory:

```powershell
# Open PowerShell as Administrator and run:
# Adjust paths if your CUDA is installed elsewhere
$cuDNN = "C:\Users\YOUR_USERNAME\Downloads\cudnn-windows-x86_64-8.9.7.29_cuda12-archive"
$CUDA = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"

Copy-Item "$cuDNN\bin\*" "$CUDA\bin\" -Force
Copy-Item "$cuDNN\include\*" "$CUDA\include\" -Force
Copy-Item "$cuDNN\lib\x64\*" "$CUDA\lib\x64\" -Force
```

7. Verify cuDNN by checking that the following files exist:
```powershell
Test-Path "$CUDA\bin\cudnn64_8.dll"
# Should return: True
```

---

## Step 3: Install Miniconda

Miniconda is a minimal installer for conda, which manages Python environments and packages.

1. Download Miniconda from: https://docs.conda.io/en/latest/miniconda.html
2. Select: **Miniconda3 Windows 64-bit**
3. Run the installer
4. Installation options:
   - **Install for**: "Just Me (recommended)"
   - **Install location**: `C:\Users\YOUR_USERNAME\miniconda3` (default is fine)
   - **Advanced Options**: Check "**Add Miniconda3 to my PATH environment variable**"
5. Click Install and wait
6. Open a **new** PowerShell window and verify:
```powershell
conda --version
# Should show: conda x.x.x
```

---

## Step 4: Create Conda Environment

1. Open **Anaconda Prompt** (search "Anaconda" in Start Menu) or PowerShell
2. Create the environment:
```powershell
conda create -n asd python=3.9 -y
```
3. Activate the environment:
```powershell
conda activate asd
```

**You must activate this environment every time you work on the project.**

You should see `(asd)` at the beginning of your prompt:
```powershell
(asd) PS C:\Users\YOUR_USERNAME>
```

---

## Step 5: Install PyTorch with CUDA

With the `asd` environment activated, install PyTorch:

```powershell
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu124
```

**This download is about 2.5GB and may take 10-30 minutes depending on your internet speed.**

Verify PyTorch can see your GPU:
```powershell
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\"}')"
```

**Expected output:**
```
PyTorch: 2.3.0+cu124
CUDA available: True
CUDA version: 12.4
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

**If CUDA available is False:**
- Check that your NVIDIA driver is installed: `nvidia-smi`
- Make sure you installed the CUDA-enabled PyTorch (the `--index-url https://download.pytorch.org/whl/cu124` part is critical)
- Try reinstalling: `pip uninstall torch torchvision torchaudio` then reinstall

---

## Step 6: Install Project Dependencies

1. Navigate to the project directory:
```powershell
cd C:\path\to\lightweight-asd
```

2. Install all Python dependencies:
```powershell
pip install -r requirements.txt
```

This installs: timm, librosa, facenet-pytorch, tensorboard, scipy, numpy, pandas, Pillow, opencv-python, and other required packages.

3. Verify key packages:
```powershell
python -c "import timm; import librosa; import facenet_pytorch; print('All packages imported successfully')"
```

---

## Step 7: Install FFmpeg

FFmpeg is required for audio extraction from videos.

### Option A: Using Chocolatey (Recommended)

1. Install Chocolatey (package manager for Windows):
```powershell
# Open PowerShell as Administrator and run:
Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
```

2. Install FFmpeg:
```powershell
choco install ffmpeg -y
```

3. Verify:
```powershell
ffmpeg -version
# Should show version information
```

### Option B: Manual Installation

1. Download from: https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.7z
2. Extract the 7z archive (you may need 7-Zip: https://www.7-zip.org/)
3. Move the extracted `ffmpeg` folder to `C:\ffmpeg`
4. Add to PATH:
   - Search "Environment Variables" in Start Menu
   - Click "Edit the system environment variables"
   - Click "Environment Variables"
   - Under "User variables", find "Path", click "Edit"
   - Click "New" and add: `C:\ffmpeg\bin`
   - Click OK on all dialogs
5. Open a **new** PowerShell window and verify:
```powershell
ffmpeg -version
```

---

## Step 8: Download the Project

If you haven't already downloaded the project:

```powershell
# Option 1: Clone from GitHub (if published)
git clone https://github.com/YOUR_USERNAME/lightweight-asd.git
cd lightweight-asd

# Option 2: Or extract the provided ZIP file and navigate to it
cd C:\path\to\lightweight-asd
```

The project structure should look like:
```
lightweight-asd/
|-- model/
|-- data/
|-- utils/
|-- scripts/
|-- train.py
|-- eval.py
|-- demo.py
|-- config.yaml
|-- requirements.txt
```

---

## Step 9: Prepare the Dataset

### Option A: Download Pre-extracted Features (Recommended - Faster)

1. Download pre-extracted face crops and audio features from the TalkNet repository:
```powershell
# The dataset is large (~20GB). Use a download manager if possible.
# Visit: https://github.com/TaoRuijie/TalkNet-ASD
# Download the pre-extracted features and place them in:
#   data/ava/train/
#   data/ava/val/
```

2. Download AVA-ActiveSpeaker annotations:
```powershell
python scripts/download_ava.py --output data/ava/
```

### Option B: Extract from Raw Videos (Takes Longer)

1. Download AVA movie clips from YouTube using yt-dlp:
```powershell
pip install yt-dlp
python scripts/download_ava_videos.py --output data/ava/videos/
```

2. Extract faces and audio:
```powershell
python scripts/extract_faces.py --video_dir data/ava/videos/ --output_dir data/ava/faces/
python scripts/extract_audio.py --video_dir data/ava/videos/ --output_dir data/ava/audio/
```

**This process takes several hours for the full dataset.**

---

## Step 10: Verify Installation

Run the verification script:

```powershell
# Make sure you're in the project directory and the asd environment is active
conda activate asd
cd C:\path\to\lightweight-asd

python -c "
import torch
import sys

print('=' * 60)
print('LightweightTalkNet - Installation Verification')
print('=' * 60)

# Check Python
print(f'Python: {sys.version}')

# Check PyTorch and CUDA
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

# Check key imports
try:
    from model.lightweight_talknet import LightweightTalkNet
    model = LightweightTalkNet()
    params = sum(p.numel() for p in model.parameters())
    print(f'Model loaded successfully: {params:,} parameters')
except Exception as e:
    print(f'Model loading failed: {e}')

# Check GPU memory for training
if torch.cuda.is_available():
    dummy_input = torch.randn(1, 3, 112, 112).cuda()
    print('GPU test passed: Can allocate tensors on GPU')

print('=' * 60)
print('Verification complete!')
"
```

If all checks pass, you're ready to train!

---

## Running Training

```powershell
# Activate environment
conda activate asd
cd C:\path\to\lightweight-asd

# Train LightweightTalkNet
python train.py --config config.yaml --model lightweight

# Train TalkNet baseline (for comparison)
python train.py --config config.yaml --model talknet

# Monitor training with TensorBoard
# Open a NEW terminal and run:
tensorboard --logdir runs/
# Then open http://localhost:6006 in your browser
```

**Training takes approximately 8-12 hours on an RTX 4060 Laptop GPU for 50 epochs.**

**Tips:**
- If you get OOM (out of memory) errors, reduce batch size in `config.yaml`: `batch_size: 8`
- To resume training after interruption: `python train.py --resume checkpoints/latest.pth`
- Training saves checkpoints every 5 epochs automatically

---

## Running Evaluation

```powershell
conda activate asd
cd C:\path\to\lightweight-asd

# Evaluate the best checkpoint
python eval.py --checkpoint checkpoints/lightweight_best.pth --model lightweight --split val

# Benchmark inference speed
python benchmark.py --checkpoint checkpoints/lightweight_best.pth --model lightweight
```

---

## Running Demo

```powershell
conda activate asd
cd C:\path\to\lightweight-asd

# Process a video file
python demo.py --video path\to\your\video.mp4 --output output_video.mp4

# Process with live display (requires display)
python demo.py --video path\to\your\video.mp4 --output output_video.mp4 --display

# Use webcam (device 0)
python demo.py --webcam 0 --display
```

---

## Troubleshooting

### Issue: `CUDA out of memory` during training

**Solution:** Reduce batch size in `config.yaml`:
```yaml
training:
  batch_size: 8  # or even 4
```
Or enable gradient checkpointing (trades speed for memory).

### Issue: `ModuleNotFoundError: No module named 'torch'`

**Solution:** Make sure the conda environment is activated:
```powershell
conda activate asd
```

### Issue: `nvcc` not found after CUDA installation

**Solution:** Add CUDA to your PATH manually:
```powershell
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin", "User")
```
Then restart PowerShell.

### Issue: `ffmpeg` not found

**Solution:** Make sure FFmpeg is in your PATH:
```powershell
# Check
Get-Command ffmpeg

# If not found, add manually:
[Environment]::SetEnvironmentVariable("Path", $env:Path + ";C:\ffmpeg\bin", "User")
```

### Issue: `timm` package import error

**Solution:**
```powershell
pip install --upgrade timm
```

### Issue: Slow data loading during training

**Solution:** Increase number of worker processes in `config.yaml`:
```yaml
training:
  num_workers: 4  # Increase if you have more CPU cores
```

### Issue: Windows path errors (`\` vs `/`)

**Solution:** All scripts in this project use `os.path.join()` or `pathlib.Path` which handles Windows paths correctly. If you encounter issues, make sure you're using the latest version of the code.

### Issue: facenet-pytorch MTCNN error

**Solution:** Update facenet-pytorch:
```powershell
pip install --upgrade facenet-pytorch
```
If the error persists, you may need to install a specific version:
```powershell
pip install facenet-pytorch==2.5.3
```

### Issue: Long path errors on Windows

Windows has a 260-character path limit. If you encounter this:

1. Open Group Policy Editor (gpedit.msc)
2. Navigate to: Computer Configuration > Administrative Templates > System > Filesystem
3. Enable "Enable Win32 long paths"
4. Restart your computer

Or use the registry method (PowerShell as Administrator):
```powershell
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

---

## Quick Reference Card

```powershell
# Daily workflow
conda activate asd
cd C:\path\to\lightweight-asd

# Train
python train.py --config config.yaml --model lightweight

# Evaluate
python eval.py --checkpoint checkpoints/lightweight_best.pth --model lightweight

# Demo
python demo.py --video video.mp4 --output out.mp4

# TensorBoard (in separate terminal)
tensorboard --logdir runs/
```

---

## Getting Help

If you encounter issues not covered here:

1. Check the error message carefully - PyTorch errors often suggest solutions
2. Verify your environment: `python -c "import torch; print(torch.__version__)"`
3. Check GPU availability: `nvidia-smi`
4. Try reinstalling the problematic package
5. Check the project's GitHub Issues page
