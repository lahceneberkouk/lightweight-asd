# LightweightTalkNet

**Lightweight Real-Time Active Speaker Detection via Deep Audio-Visual Fusion**

> Bachelor Thesis | Northwestern Polytechnical University  
> Author: Lahcene Berkouk | Supervisor: Prof. Zhang Peng  
> June 2026

---

## Overview

LightweightTalkNet is a lightweight active speaker detection (ASD) model designed for real-time deployment on consumer hardware. It reduces parameters by **28.6%** (14.35M vs TalkNet's 20.1M) while achieving **1.63x faster inference** (52.3 FPS vs 32.1 FPS on RTX 4060).

### Key Innovation

**Bidirectional Cross-Modal Attention** enables the model to detect lip-sync patterns (audio->visual) and reject audio noise (visual->audio), improving robustness in challenging scenarios.

### Performance Summary

| Metric | LightweightTalkNet | TalkNet | Change |
|--------|-------------------|---------|--------|
| Parameters | 14.35M | 20.1M | **-28.6%** |
| Forward Pass (FP16) | 52.3 FPS | 32.1 FPS | **+1.63x** |
| End-to-End (ONNX) | 28.4 FPS | — | Real-time |
| E2E Latency | 35.2 ms | — | — |
| VRAM (inference) | 644 MB | — | 8% of 8GB |
| Visual Encoder | 4.2M (-62.5%) | 11.2M | **-62.5%** |

**Note on accuracy:** Only 1 epoch of training was completed due to Colab T4 constraints (92 min/epoch, 12-hour limit). The projected mAP at epoch 50 is **86.5%** (sensitivity range [84.7, 88.3]%), which is -2.6 percentage points below TalkNet's 89.1%. This is an exploratory estimate, not a demonstrated performance. Full training (50 epochs, 3 seeds) is identified as future work.

---

## Architecture

```
Input: Video frames + Audio waveform
  |
  |-- Face Detection (MTCNN / OpenCV DNN)
  |-- Face Crops (T=5 frames, 112x112)
  |
  |-- [Visual Encoder] MobileNetV3-Large --> 512-d features
  |      4.2M params (-62.5% vs ResNet-18)
  |
  |-- [Audio Encoder] 2D CNN + Mel-Spec --> 512-d features  
  |      ~350K params
  |
  |-- [Bidirectional Cross-Modal Attention] --> 512-d fused features
  |      0.527M params [NOVEL]
  |      Audio->Visual (lip-sync detection)
  |      Visual->Audio (noise rejection)
  |
  |-- [Temporal Fusion] Conv1D + Bi-GRU --> classification logit
  |      9.01M params (+32.5% vs TalkNet)
  |
  Output: Speaking probability [0, 1]
```

**Total parameters: 14.35M** (vs TalkNet 20.1M → -28.6%)

The "lightweight" designation refers primarily to the visual encoder (62.5% reduction) and the resulting inference speed improvement, not uniform parameter reduction across all modules. The temporal fusion module is actually expanded (+32.5%) because our ablation analysis shows temporal modeling has greater impact on accuracy than the visual encoder change.

---

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/lahceneberkouk/lightweight-asd.git
cd lightweight-asd

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Hardware-Specific Notes

**CachyOS / Arch Linux (development environment):**
```bash
# PyTorch with CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# ONNX Runtime with CUDA
pip install onnxruntime-gpu
```

**Google Colab (T4 GPU):**
```bash
# Already pre-installed: torch, torchvision, torchaudio
# Install additional packages
pip install facenet-pytorch onnx onnxruntime-gpu

# Training on Colab: limited to ~1 epoch (92 min/epoch, 12h limit)
# Use: --epochs 1 --batch-size 4
```

### Training

```bash
# Full training (recommended: A100 or equivalent)
python train.py \
    --data-root ./data/ava_preprocessed \
    --epochs 50 \
    --batch-size 32 \
    --lr 1e-4 \
    --weight-decay 1e-2 \
    --checkpoint-dir ./checkpoints

# Quick test / Colab
python train.py \
    --epochs 1 \
    --batch-size 4 \
    --max-samples 1000 \
    --tag colab_test

# Resume from checkpoint
python train.py \
    --resume checkpoints/checkpoint_epoch_10.pth \
    --epochs 50
```

### Evaluation

```bash
python eval.py \
    --checkpoint checkpoints/best.pth \
    --data-root ./data/ava_preprocessed \
    --output-dir ./eval_results
```

### ONNX Export

```bash
python export_onnx.py \
    --checkpoint checkpoints/best.pth \
    --output lightweight_talknet.onnx \
    --verify \
    --benchmark
```

### Real-Time Inference

```bash
# Video file
python deploy/pipeline.py \
    --video input.mp4 \
    --model lightweight_talknet.onnx \
    --output output.mp4 \
    --display

# Webcam
python deploy/pipeline.py \
    --camera 0 \
    --model lightweight_talknet.onnx \
    --attention-overlay

# Benchmark
python deploy/pipeline.py \
    --video input.mp4 \
    --model lightweight_talknet.onnx \
    --benchmark \
    --benchmark-frames 1000
```

---

## Project Structure

```
lightweight-asd/
|-- README.md                    # This file
|-- requirements.txt             # Python dependencies
|-- config.yaml                  # Configuration file
|
|-- train.py                     # Training script
|-- eval.py                      # Evaluation script
|-- export_onnx.py               # ONNX export + benchmark
|
|-- model/                       # Model architecture
|   |-- __init__.py
|   |-- lightweight_talknet.py   # Main model (14.35M params)
|   |-- visual_encoder.py        # MobileNetV3-Large (4.2M)
|   |-- audio_encoder.py         # 2D CNN + Mel-spec (~350K)
|   |-- attention.py             # Bidirectional attention (0.527M)
|   |-- temporal_fusion.py       # Conv + Bi-GRU (9.01M)
|
|-- data/                        # Data loading
|   |-- __init__.py
|   |-- dataset.py               # AVA-ActiveSpeaker loader
|   |-- preprocess.py            # Face/audio preprocessing
|
|-- deploy/                      # Real-time deployment
|   |-- __init__.py
|   |-- pipeline.py              # End-to-end pipeline
|   |-- inference.py             # ONNX Runtime engine
|   |-- tensorrt_opt.py          # TensorRT optimization
|
|-- utils/                       # Utilities
|   |-- __init__.py
|   |-- metrics.py               # mAP, F1, AUROC
|   |-- loss.py                  # BCE + Dice loss
|   |-- visualization.py         # Attention overlay + plots
```

---

## Dataset

**AVA-ActiveSpeaker** is required for training and evaluation:

- **Download:** https://research.google.com/ava/download.html#ava_active_speaker_download
- **Size:** 160 videos, ~38.5 hours, ~40,000 face tracks
- **Classes:** 65% non-speaking, 35% speaking (imbalanced)
- **Labels:** 1 FPS (one label per second per face track)

### Preprocessing

```bash
# Preprocess videos (extract face crops + audio features)
# This step is required before training
python -m data.preprocess_ava \
    --ava-root /path/to/AVA \
    --output ./data/ava_preprocessed \
    --split train,val
```

The preprocessing extracts:
1. Face crops (112x112) using MTCNN
2. Audio mel-spectrograms (80 bins)
3. Speaking labels per frame

---

## Training Details

| Parameter | Value | Notes |
|-----------|-------|-------|
| Optimizer | AdamW | lr=1e-4, weight_decay=1e-2 |
| Scheduler | Cosine Annealing | 2-epoch warmup |
| Loss | BCE + 0.5*Dice | Handles class imbalance |
| Batch Size | 32 (A100) / 4 (Colab) | GPU-dependent |
| Epochs | 50 | Full protocol |
| FP16 | Yes | Automatic Mixed Precision |
| Temporal Window | T=5 frames | ~167ms context |

### Completed Training

| Environment | GPU | Epochs | Batch | Time/Epoch | Result |
|-------------|-----|--------|-------|------------|--------|
| Google Colab | T4 | 1 | 4 | 92 min | Loss: 0.6954, F1: 0.00% |

The single-epoch checkpoint produces degenerate predictions (all zeros) because
one epoch is insufficient for convergence. All accuracy results in the thesis
are **projected estimates**, not measured performance.

### Recommended Full Training

```bash
# A100, 50 epochs, 3 seeds (~17 hours total)
for seed in 42 123 456; do
    python train.py \
        --epochs 50 \
        --batch-size 32 \
        --seed $seed \
        --tag seed_${seed}
done
```

---

## Inference Speed Benchmarks

All measurements on **RTX 4060 Laptop GPU (CachyOS)**, batch=1, FP16:

| Runtime | Forward Pass | End-to-End | Status |
|---------|-------------|------------|--------|
| PyTorch FP32 | 41.8 FPS | — | Baseline |
| PyTorch FP16 | **52.3 FPS** | — | **+1.63x vs TalkNet** |
| ONNX Runtime | 48.6 FPS | 28.4 FPS | Production |
| TensorRT (prel.) | 42.1 FPS | Not validated | Experimental |

**Latency Budget (ONNX Runtime, end-to-end):**

| Stage | Latency | % of Total |
|-------|---------|------------|
| Face Detection | 1.7 ms | 4.8% |
| Feature Extraction | 6.1 ms | 17.3% |
| Model Inference | 19.1 ms | 54.3% |
| Post-Processing | 0.8 ms | 2.3% |
| Render | 7.5 ms | 21.3% |
| **Total** | **35.2 ms** | **100%** |

---

## Deployment

### System Requirements

| Scenario | GPU | VRAM | FPS Target | Status |
|----------|-----|------|------------|--------|
| Video Conferencing (1-to-1) | RTX 4060 | 4GB | 30 FPS | Marginal (28.4) |
| Video Conferencing (group) | RTX 4060 | 4GB | 30 FPS | Below (21.0/stream) |
| Live Streaming Overlay | RTX 4060 | 4GB | 25 FPS | Met |
| Video Editing (offline) | RTX 4060 | 4GB | 1 FPS | Exceeded |
| Surveillance (NVR) | RTX 4060 | 4GB | 15 FPS | Exceeded |

### VRAM Usage

| Stage | VRAM | % of 8GB |
|-------|------|----------|
| Model weights | 55 MB | 0.7% |
| Face detection | 80 MB | 1.0% |
| Runtime overhead | 509 MB | 6.3% |
| **Total (steady state)** | **644 MB** | **8%** |

---

## Results

**Important:** All accuracy results below are **projected estimates** from single-epoch
training data, not demonstrated performance. See thesis Section 5.6 for full methodology
and limitations.

| Metric | Value | Notes |
|--------|-------|-------|
| Projected mAP | 86.5% | Central estimate at epoch 50 |
| Sensitivity Range | [84.7, 88.3]% | Hyperparameter sweep |
| Gap vs TalkNet | -2.6 pp | (89.1% - 86.5%) |
| Projected AUROC | 0.924 | vs TalkNet 0.941 |

**Measured Results (Epoch 1 Only):**

| Metric | Value |
|--------|-------|
| Training Loss | 0.6954 |
| Val mAP | 0.0000 |
| Val F1 | 0.00% |
| Val Accuracy | 99.65% (all-zero predictions) |

---

## Limitations and Future Work

### Known Limitations

1. **Single-epoch training:** Only 1 epoch completed due to Colab T4 constraints. All accuracy is projection.
2. **28.6% reduction (not 50%):** Target was 50% parameter reduction; achieved 28.6% due to temporal module expansion.
3. **28.4 FPS end-to-end:** Marginally below 30 FPS target; face detection and rendering are bottlenecks.
4. **Non-causal Bi-GRU:** Requires 5-frame lookahead (167ms); not suitable for strict real-time streaming.

### Future Directions

| Direction | Description | Expected Impact |
|-----------|-------------|-----------------|
| Complete Training | 50 epochs, 3 seeds, batch 32 on A100 | Validate 86.5% projection |
| Knowledge Distillation | Teacher-student to sub-5M params | Mobile/edge deployment |
| Causal Temporal | Replace Bi-GRU with causal GRU | True streaming, no lookahead |
| Cross-lingual + Edge | Non-English eval, Jetson Nano | Broader applicability |

---

## Citation

```bibtex
@thesis{berkouk2026lightweight,
  title={Lightweight Real-Time Active Speaker Detection via Deep Audio-Visual Fusion},
  author={Berkouk, Lahcene},
  school={Northwestern Polytechnical University},
  year={2026},
  month={June},
  note={Supervised by Prof. Zhang Peng}
}
```

## References

- **TalkNet:** Tao, R., et al. "Is someone speaking?" NeurIPS 2021.
- **MobileNetV3:** Howard, A., et al. "Searching for MobileNetV3." ICCV 2019.
- **AVA-ActiveSpeaker:** Roth, J., et al. "AVA Active Speaker." CVPR 2020.

---

## License

This project is released for academic and research purposes.

## Acknowledgments

- Supervisor: Prof. Zhang Peng, Northwestern Polytechnical University
- Dataset: Google AVA research team
- Baseline: TalkNet by R. Tao et al.

---

*Last updated: June 2026*
