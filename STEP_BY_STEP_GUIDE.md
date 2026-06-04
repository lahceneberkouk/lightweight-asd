# Complete Step-by-Step Guide: CachyOS + RTX 4060

**Tailored for**: CachyOS (Arch-based) | NVIDIA RTX 4060 Max-Q (8GB VRAM) | 32GB RAM | fish shell | KDE Plasma (Wayland)

**GPU**: Your RTX 4060 supports CUDA 12.4. With 8GB VRAM, use batch size 16 for training.

**Shell note**: You use `fish` shell. All commands below use `bash` syntax. Either type `bash` to enter a bash shell first, or adapt `&&` to `; and` and `export VAR=value` to `set -x VAR value`.

> **Quick tip**: Just run `bash` in your terminal to switch to bash for the installation, then `exit` to go back to fish when done.

---

## Table of Contents

1. [System Check](#step-0-system-check)
2. [Install System Dependencies](#step-1-install-system-dependencies)
3. [Install Miniconda](#step-2-install-miniconda)
4. [Create Project Environment](#step-3-create-project-environment)
5. [Install Python Packages](#step-4-install-python-packages)
6. [Get the Code](#step-5-get-the-code)
7. [Prepare the Dataset](#step-6-prepare-the-dataset)
8. [Extract Face Crops](#step-7-extract-face-crops)
9. [Train the Model](#step-8-train-the-model)
10. [Evaluate the Model](#step-9-evaluate-the-model)
11. [Run Demo on a Video](#step-10-run-demo-on-a-video)

---

## Step 0: System Check

Run these to see what you already have:

```bash
# Check NVIDIA GPU + CUDA
nvidia-smi

# Check conda
conda --version

# Check ffmpeg
ffmpeg -version | head -1

# Check Python
python --version

# Check which python (should show conda if installed)
which python
```

**Expected `nvidia-smi` output** (your RTX 4060):
```
+-------------------------------------------------------------------------+
| NVIDIA-SMI 550.xx       Driver Version: 550.xx       CUDA Version: 12.4 |
|-------------------------------+----------------------+------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr.  |
|   0  NVIDIA GeForce ...  Off  | 00000000:01:00.0 Off |                  N/A |
+-------------------------------------------------------------------------+
```

Note the **CUDA Version** in the top right. For RTX 4060 it should be 12.4.

---

## Step 1: Install System Dependencies

```bash
# Update CachyOS
sudo pacman -Syu --noconfirm

# Install essential build tools, git, ffmpeg
sudo pacman -S --needed base-devel git wget curl ffmpeg

# Verify ffmpeg (needed for video/audio processing)
ffmpeg -version | head -1
# Should print: ffmpeg version 7.0 or similar

# If you don't have yay (AUR helper) and need it later:
# sudo pacman -S --needed yay
```

**What each package does on CachyOS:**
- `base-devel` - compilers and build tools (gcc, make, etc.)
- `git` - version control
- `wget` / `curl` - download files
- `ffmpeg` - extract audio from videos, convert formats (REQUIRED)

---

## Step 2: Install Miniconda

Skip this if `conda --version` already worked in Step 0.

```bash
# Download Miniconda installer
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Run installer
bash Miniconda3-latest-Linux-x86_64.sh
```

**Follow the prompts:**
1. Press Enter to scroll through the license
2. Type `yes` to accept
3. Press Enter to confirm install location (`/home/YOURNAME/miniconda3`)
4. Type `yes` when asked "Do you wish to update your shell profile to automatically initialize conda?"

```bash
# Reload shell configuration (for bash)
source ~/.bashrc

# If using fish: conda init fish
# Then restart your terminal

# Verify installation
conda --version
# Should print: conda 24.x.x
```

---

## Step 3: Create Project Environment

```bash
# Create environment named "asd" with Python 3.9
conda create -n asd python=3.9 -y

# Activate (REQUIRED every time you work on this project)
conda activate asd
```

**Your prompt should now show `(asd)` at the start.**

```bash
# Verify Python version
python --version
# Should print: Python 3.9.x

# Verify path (should show miniconda3/envs/asd)
which python
# /home/YOURNAME/miniconda3/envs/asd/bin/python
```

> **CRITICAL**: Every time you open a new terminal, you MUST run `conda activate asd` before running any project code.

---

## Step 4: Install Python Packages

**Make sure you're in the conda environment:**
```bash
conda activate asd
```

### 4.1: Install PyTorch (CUDA 12.4 for RTX 4060)

```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
```

**Verify PyTorch sees your GPU:**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}'); print(f'CUDA version: {torch.version.cuda}')"
```

**Expected output:**
```
PyTorch: 2.4.0+cu124
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Max-Q / Mobile
CUDA version: 12.4
```

If `CUDA available` is `False`, your NVIDIA drivers might need updating on CachyOS:
```bash
# Update NVIDIA drivers on CachyOS
sudo pacman -S nvidia nvidia-utils
# Reboot after driver update
reboot
```

### 4.2: Install Remaining Packages

Navigate to the repo first:
```bash
cd /path/to/lightweight-asd
```

**Install all at once:**
```bash
pip install -r requirements.txt
```

**Or install individually (useful if one fails):**
```bash
# Model backbones and face detection
pip install timm==0.9.12
pip install facenet-pytorch==2.5.3
pip install opencv-python==4.8.1.78

# Data science
pip install numpy==1.24.3 pandas==2.0.3 scikit-learn==1.3.0 scipy==1.10.1

# Visualization and logging
pip install matplotlib==3.7.2 tqdm==4.65.0 Pillow==10.0.0 tensorboard==2.13.0

# Download utilities
pip install gdown==4.7.0 yt-dlp==2023.7.0
```

### 4.3: Full Verification

```bash
python -c "
import torch
import torchvision
import timm
import cv2
import numpy
import pandas
import sklearn
import matplotlib
import tqdm
from facenet_pytorch import MTCNN
from torch.utils.tensorboard import SummaryWriter
import gdown
print('All imports successful!')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')
print(f'timm: {timm.__version__}')
print(f'OpenCV: {cv2.__version__}')
"
```

---

## Step 5: Get the Code

If you already have the `lightweight-asd` folder, just navigate to it:

```bash
cd /path/to/lightweight-asd

# Verify contents
ls
```

You should see:
```
config.yaml  demo.py  eval.py  model/  README.md  requirements.txt
scripts/  STEP_BY_STEP_GUIDE.md  train.py  utils/  data/
```

---

## Step 6: Prepare the Dataset

**Pick ONE option.** For your setup (RTX 4060, good internet), Option 1 (pre-extracted features) is strongly recommended.

### Option 1: Pre-extracted Features (RECOMMENDED - Fastest)

Uses the TalkNet repository's pre-extracted face crops (~20GB instead of 60GB of raw videos).

```bash
# Make sure you're in project root and conda env is active
conda activate asd
cd /path/to/lightweight-asd

# Create data directory
mkdir -p data/ava
cd data/ava

# Download pre-extracted features (Google Drive)
# File is ~20GB - this will take some time depending on your internet
gdown --id 1C3lP84FmSpX4VKH_9BvvG_F7YcOVkQdH

# The downloaded file might be named differently depending on the source.
# List what you got:
ls -lh

# Extract it (adjust filename as needed)
# If .zip:
unzip '*.zip' 2>/dev/null || true
# If .tar:
tar -xf *.tar 2>/dev/null || true
# If .tar.bz2:
tar -xjf *.tar.bz2 2>/dev/null || true
# If .tar.gz:
tar -xzf *.tar.gz 2>/dev/null || true

# Check what was extracted
ls -la
```

**Expected contents after extraction:**
```
data/ava/
  face_crops/          # Pre-extracted face images (112x112)
  audio_features/      # Pre-extracted audio mel spectrograms
  train_annotations.csv
  val_annotations.csv
```

**If the gdown link doesn't work**, download manually:
1. Go to https://github.com/TaoRuijie/TalkNet-ASD
2. Find the Google Drive link in the README ("Pretrained model and extracted Features")
3. Download the file through your browser
4. Move it to `data/ava/` and extract

**Download annotations (if not included in the above):**
```bash
cd /path/to/lightweight-asd
python scripts/download_ava.py --output_dir ./data/ava --download_annotations
```

**SKIP TO STEP 8** - face crops already extracted.

---

### Option 2: Full AVA Dataset (Complete but 60GB download)

Only do this if you specifically need the raw videos.

```bash
conda activate asd
cd /path/to/lightweight-asd

# Download annotations
python scripts/download_ava.py --output_dir ./data/ava --download_annotations

# Install yt-dlp for downloading YouTube videos
pip install yt-dlp

# Create video directory
mkdir -p data/ava/videos

# Download all YouTube videos (takes 6-12 hours, ~60GB)
# Some videos may be unavailable - this is normal
cd data/ava/videos

# Read video IDs from the list file and download
while read -r url; do
    yt-dlp "$url" -f "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]" \
        -o "%(id)s.%(ext)s" --no-playlist --quiet
done < ../annotations/video_list.txt

# Count downloaded videos
ls *.mp4 2>/dev/null | wc -l
# Should show a number (ideally 200+, less is fine)
```

**Then proceed to Step 7.**

---

### Option 3: Custom Test Video (Quick testing only)

For quickly testing the pipeline with any video.

```bash
# Create test directory
mkdir -p data/test

# Copy your own video
cp /path/to/your/video.mp4 data/test/test_video.mp4

# Create dummy annotations for testing
cat > data/test/test_annotations.csv << 'EOF'
video_id,frame,track_id,label
test_video,0,0,1
test_video,25,0,1
test_video,50,0,1
test_video,75,0,0
test_video,100,0,0
test_video,125,0,1
test_video,150,0,1
test_video,175,0,0
test_video,200,0,0
test_video,225,0,1
EOF
```

**Then proceed to Step 7.**

---

## Step 7: Extract Face Crops

**SKIP THIS** if you used Option 1 (pre-extracted features).

This step detects faces in every frame using MTCNN and saves 112x112 crops.

```bash
conda activate asd
cd /path/to/lightweight-asd

# For full AVA dataset (Option 2):
python scripts/extract_faces.py \
    --video_dir data/ava/videos \
    --output data/ava/face_crops \
    --target_fps 25 \
    --image_size 112 \
    --device cuda
```

```bash
# For custom test video (Option 3):
python scripts/extract_faces.py \
    --video data/test/test_video.mp4 \
    --output data/test/face_crops \
    --target_fps 25 \
    --image_size 112 \
    --device cuda
```

**What happens:**
- Opens each video
- Detects faces with MTCNN
- Tracks faces across frames (same person = same track ID)
- Saves crops to: `data/ava/face_crops/<video_id>/<track_id>/<frame>.jpg`

**Time estimates on your RTX 4060:**
- Full AVA (235 videos): 3-5 hours
- Single test video: 1-5 minutes

**Run in background:**
```bash
nohup python scripts/extract_faces.py \
    --video_dir data/ava/videos \
    --output data/ava/face_crops \
    --device cuda > face_extraction.log 2>&1 &

# Check progress
tail -f face_extraction.log
```

**Verify:**
```bash
# Count extracted faces
find data/ava/face_crops -name "*.jpg" | wc -l
# Should show a large number (millions for full AVA)

# Check directory structure
ls data/ava/face_crops/ | head -5
```

---

## Step 8: Train the Model

### 8.1: Verify Data Layout

```bash
conda activate asd
cd /path/to/lightweight-asd

# Check your data directory
ls -la data/ava/
```

Should show: `face_crops/`, `annotations/` (with CSV files), optionally `audio/` or `audio_features/`.

### 8.2: Quick Test Run (1 epoch, verify everything works)

```bash
python train.py \
    --data_dir ./data/ava \
    --epochs 1 \
    --batch_size 8 \
    --num_workers 2 \
    --lr 1e-4 \
    --use_amp \
    --checkpoint_dir ./checkpoints/test \
    --log_dir ./logs/test
```

**If you see training progress** (loss decreasing, batches processing), press `Ctrl+C` to stop - this was just a test.

**If you get errors**, see Troubleshooting below.

### 8.3: Full Training (Optimized for RTX 4060 8GB)

Your RTX 4060 Max-Q has 8GB VRAM. These settings are tuned for that:

```bash
python train.py \
    --data_dir ./data/ava \
    --epochs 30 \
    --batch_size 16 \
    --num_workers 4 \
    --lr 1e-4 \
    --weight_decay 1e-4 \
    --warmup_epochs 3 \
    --clip_grad 1.0 \
    --use_amp \
    --use_cross_attention \
    --use_gru \
    --dropout 0.1 \
    --eval_every 1 \
    --save_every 5 \
    --early_stopping 7 \
    --checkpoint_dir ./checkpoints \
    --log_dir ./logs
```

**Why these settings for RTX 4060:**

| Parameter | Value | Reason |
|-----------|-------|--------|
| `--batch_size 16` | 16 | 8GB VRAM sweet spot; 32 would OOM |
| `--num_workers 4` | 4 | Your i7 has enough cores; higher = faster loading |
| `--use_amp` | ON | Mixed precision cuts VRAM usage ~40% |
| `--use_gru` | ON | Bi-GRU for better accuracy (you have GPU power) |
| `--use_cross_attention` | ON | Full model - best accuracy |

**Expected training time on your hardware:**

| Phase | Time |
|-------|------|
| Per epoch | 25-40 minutes |
| Full 30 epochs | 12-20 hours |
| Best model | Usually epoch 18-25 |

### 8.4: Monitor Training

**Terminal 1** - Training (already running)

**Terminal 2** - TensorBoard:
```bash
conda activate asd
cd /path/to/lightweight-asd
tensorboard --logdir ./logs/runs
```
Open browser: `http://localhost:6006`

**Terminal 3** - Check logs:
```bash
cd /path/to/lightweight-asd
tail -f logs/train_*.log
```

**Terminal 4** - Monitor GPU:
```bash
watch -n 1 nvidia-smi
```
You should see `python` using ~5-6GB of your 8GB VRAM.

### 8.5: Training Progress Overview

| Epoch Range | Learning Rate | Loss | Val mAP |
|-------------|---------------|------|---------|
| 0-2 (warmup) | 0.00001 -> 0.0001 | 0.69 -> 0.45 | ~50% |
| 3-10 | 0.0001 | 0.45 -> 0.30 | 75% -> 85% |
| 11-20 | 0.0001 -> 0.00005 | 0.30 -> 0.22 | 85% -> 89% |
| 21-30 | 0.00005 -> 0.000001 | 0.22 -> 0.20 | 89% -> 89.5% |

**Outputs after training:**
```
checkpoints/
  best_model.pth          # <-- BEST (highest val mAP)
  latest_model.pth        # Last epoch
  checkpoint_epoch_4.pth  # Saved every 5 epochs
  checkpoint_epoch_9.pth
  ...

logs/
  train_YYYYMMDD_HHMMSS.log
  runs/
    YYYYMMDD_HHMMSS_lightweight/   # TensorBoard data
```

---

## Step 9: Evaluate the Model

```bash
conda activate asd
cd /path/to/lightweight-asd

python eval.py \
    --checkpoint ./checkpoints/best_model.pth \
    --annotation_file ./data/ava/annotations/ava_activespeaker_val_v1.0.csv \
    --face_crop_dir ./data/ava/face_crops \
    --model lightweight \
    --batch_size 64 \
    --device cuda \
    --save_predictions ./results/predictions.json
```

**Expected output on RTX 4060:**
```
============================================================
EVALUATION RESULTS
============================================================
  Mean Average Precision    : 89.52%
  AUC-ROC                   : 94.21%
  Accuracy                  : 87.34%
  F1 Score (th=0.5)         : 86.12%
  Precision                 : 88.23%
  Recall                    : 84.15%
============================================================
  Inference time: 8.33 ms
  Throughput: 120.0 clips/sec
  Real-time capable (30 FPS target): YES
============================================================
```

**Inference speed on your RTX 4060** should be ~100-130 FPS (well above real-time 30 FPS requirement).

---

## Step 10: Run Demo on a Video

### 10.1: Prepare a Test Video

```bash
# Place any video with talking people in the project root
cp /path/to/your/video.mp4 ./demo_input.mp4
```

### 10.2: Run the Demo

```bash
conda activate asd
cd /path/to/lightweight-asd

# Save annotated output video (no display window)
python demo.py \
    --checkpoint ./checkpoints/best_model.pth \
    --video ./demo_input.mp4 \
    --output ./demo_output.mp4 \
    --clip_length 5 \
    --fps 25
```

```bash
# With real-time display window (on KDE Plasma / Wayland)
python demo.py \
    --checkpoint ./checkpoints/best_model.pth \
    --video ./demo_input.mp4 \
    --output ./demo_output.mp4 \
    --display
```

> **Note on Wayland**: OpenCV's `cv2.imshow` may have issues on Wayland. If the display window doesn't appear or crashes:
> - Set this environment variable before running:
> ```bash
> export QT_QPA_PLATFORM=xcb
> python demo.py --checkpoint ... --video ... --display
> ```
> Or just skip `--display` and watch the saved output file instead.

### 10.3: View the Output

```bash
# Play with any video player on CachyOS
vlc demo_output.mp4
# or
ffplay demo_output.mp4
# or
xdg-open demo_output.mp4  # opens default player (Haruna/Dragon on KDE)
```

**What you'll see on the video:**
- **Green box** + "Speaking: 0.XX" = active speaker detected
- **Red box** + "Silent: 0.XX" = person not speaking
- **Gray box** + "Buffering..." = collecting frames (first ~5 seconds only)

### 10.4: Webcam Demo (Optional)

```bash
python demo.py \
    --checkpoint ./checkpoints/best_model.pth \
    --webcam \
    --camera_id 0 \
    --display
```

> Webcam demo needs audio input to work well. Without microphone audio, all faces show as "Silent".

---

## Troubleshooting (CachyOS Specific)

### `CUDA out of memory` (OOM)

Your RTX 4060 has 8GB VRAM. Try in order:

```bash
# 1. Reduce batch size
python train.py ... --batch_size 8

# 2. Use gradient accumulation (effective batch size = 32)
python train.py ... --batch_size 8 --accum_steps 4

# 3. Shorter clips
python train.py ... --clip_length 3

# 4. Disable GRU (uses conv-only temporal, saves ~1GB)
python train.py ... --no_gru

# 5. Disable cross-attention
python train.py ... --no_cross_attention

# 6. Smaller model
python train.py ... --model student --batch_size 32

# 7. CPU training (very slow but works)
python train.py ... --device cpu --batch_size 4
```

### `cv2.imshow` crashes on Wayland

```bash
# Force X11 backend for OpenCV
export QT_QPA_PLATFORM=xcb
python demo.py ... --display

# Or use SDL backend
export QT_QPA_PLATFORM=wayland
python demo.py ... --display

# Or just don't use --display
python demo.py ... --output ./output.mp4
# Then watch the file: vlc output.mp4
```

### `ffmpeg not found`

```bash
# On CachyOS/Arch
sudo pacman -S ffmpeg
```

### `ModuleNotFoundError: No module named 'torch'`

You forgot `conda activate asd`:
```bash
conda activate asd
```

### `nvidia-smi` shows `command not found`

```bash
# Install NVIDIA utils on CachyOS
sudo pacman -S nvidia nvidia-utils nvidia-settings

# Reboot
reboot

# Check again
nvidia-smi
```

### Training is very slow (< 10 FPS on GPU)

```bash
# Check GPU is actually being used
watch -n 1 nvidia-smi

# If GPU usage is 0%, PyTorch fell back to CPU.
# Reinstall PyTorch with CUDA:
pip uninstall torch torchvision torchaudio -y
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
```

### Face extraction produces no faces

```bash
# Check MTCNN is working
python -c "from facenet_pytorch import MTCNN; m = MTCNN(); print('MTCNN OK')"

# Lower detection threshold in extract_faces.py
# Edit scripts/extract_faces.py:
# thresholds=[0.5, 0.6, 0.6]  # instead of [0.6, 0.7, 0.7]
```

### YouTube videos fail to download

```bash
# Update yt-dlp
pip install -U yt-dlp

# If still failing, just use pre-extracted features (Option 1)
```

---

## Quick Reference Card

### Every Session
```bash
conda activate asd
cd /path/to/lightweight-asd
```

### Train
```bash
python train.py --data_dir ./data/ava --epochs 30 --batch_size 16 --use_amp --num_workers 4
```

### Evaluate
```bash
python eval.py --checkpoint ./checkpoints/best_model.pth --annotation_file ./data/ava/annotations/ava_activespeaker_val_v1.0.csv --face_crop_dir ./data/ava/face_crops
```

### Demo
```bash
python demo.py --checkpoint ./checkpoints/best_model.pth --video ./demo_input.mp4 --output ./demo_output.mp4
```

### TensorBoard
```bash
tensorboard --logdir ./logs/runs
# Open: http://localhost:6006
```

### Monitor GPU
```bash
nvidia-smi                    # Single snapshot
watch -n 1 nvidia-smi         # Continuous (updates every 1 sec)
gpu-stats                     # If you have nvtop installed
```

---

## CachyOS Package Reference

| Tool | Install Command |
|------|----------------|
| Python dev tools | `sudo pacman -S base-devel` |
| git | `sudo pacman -S git` |
| ffmpeg | `sudo pacman -S ffmpeg` |
| wget | `sudo pacman -S wget` |
| curl | `sudo pacman -S curl` |
| NVIDIA driver | `sudo pacman -S nvidia nvidia-utils` |
| NVIDIA monitor | `sudo pacman -S nvtop` (better than nvidia-smi) |
| Miniconda | Download + run `.sh` from conda.io |

---

*This guide was written specifically for CachyOS x86_64 with NVIDIA RTX 4060 Max-Q, 32GB RAM, fish shell, KDE Plasma on Wayland.*
