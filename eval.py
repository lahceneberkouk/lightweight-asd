#!/usr/bin/env python3
"""
Evaluation script for LightweightTalkNet.

Usage:
    # Evaluate trained model
    python eval.py --checkpoint checkpoints/best.pth --data-root ./data/ava_preprocessed
    
    # With attention visualization
    python eval.py --checkpoint checkpoints/best.pth --save-attention --output-dir ./eval_results

Computes:
    - mAP (mean Average Precision)
    - F1 Score
    - Accuracy
    - AUROC
    - Confusion Matrix
    - ROC Curve
"""

import os
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast

from model import LightweightTalkNet, build_model
from data import get_data_loaders
from utils import (
    evaluate_all_metrics,
    plot_confusion_matrix,
    AttentionVisualizer,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate LightweightTalkNet')
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data-root', type=str, default='./data/ava_preprocessed',
                       help='Path to preprocessed data')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--temporal-window', type=int, default=5)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='./eval_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--save-attention', action='store_true',
                       help='Save attention visualizations')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Limit samples for quick testing')
    
    args = parser.parse_args()
    return args


@torch.no_grad()
def evaluate_model(model, val_loader, device, args):
    """Run full evaluation."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    print("Running evaluation...")
    for batch_idx, batch in enumerate(val_loader):
        face_crops = batch['face_crops'].to(device)
        audio_feats = batch['audio_feat'].to(device)
        labels = batch['label']
        
        B = audio_feats.shape[0]
        dummy_waveform = torch.randn(B, args.temporal_window * 16000).to(device)
        
        with autocast():
            logits = model(face_crops, dummy_waveform)
        
        probs = torch.sigmoid(logits).cpu().numpy()
        
        all_probs.extend(probs.flatten().tolist())
        all_labels.extend(labels.numpy().flatten().tolist())
        
        if (batch_idx + 1) % 50 == 0:
            print(f"  Processed {(batch_idx + 1) * args.batch_size} samples...")
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    # Compute all metrics
    metrics = evaluate_all_metrics(all_probs, all_labels)
    
    return all_probs, all_labels, metrics


def plot_roc_curve(labels, probs, save_path):
    """Plot ROC curve."""
    from sklearn.metrics import roc_curve
    
    fpr, tpr, _ = roc_curve(labels, probs)
    auroc = metrics = evaluate_all_metrics(probs, labels)['AUROC']
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'LightweightTalkNet (AUC = {auroc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC = 0.500)')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  ROC curve saved: {save_path}")


def plot_precision_recall(labels, probs, save_path):
    """Plot precision-recall curve."""
    from sklearn.metrics import precision_recall_curve
    
    precision, recall, _ = precision_recall_curve(labels, probs)
    map_score = evaluate_all_metrics(probs, labels)['mAP']
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, 'g-', linewidth=2, label=f'mAP = {map_score:.3f}')
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  PR curve saved: {save_path}")


def main():
    args = parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("LightweightTalkNet Evaluation")
    print("=" * 60)
    
    # Load model
    print(f"\n[Model] Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Build model with default config (adjust if needed)
    model = build_model().to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Data loader
    print("\n[Data] Loading validation set...")
    _, val_loader = get_data_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        temporal_window=args.temporal_window,
        num_workers=args.num_workers,
        balance_train=False,
        max_val_samples=args.max_samples,
    )
    print(f"  Val batches: {len(val_loader)}")
    
    # Evaluate
    print("\n[Eval] Computing metrics...")
    probs, labels, metrics = evaluate_model(model, val_loader, device, args)
    
    # Print results
    print("\n" + "=" * 40)
    print("Evaluation Results")
    print("=" * 40)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:20s}: {v:.4f}")
    print("=" * 40)
    
    # Save results to JSON
    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Results saved: {results_path}")
    
    # Generate plots
    print("\n[Plots] Generating visualizations...")
    
    # Confusion matrix
    pred_labels = (probs >= 0.5).astype(int)
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, pred_labels)
    plot_confusion_matrix(
        cm, ['Not Speaking', 'Speaking'],
        os.path.join(args.output_dir, 'confusion_matrix.png'),
    )
    
    # Normalized confusion matrix
    plot_confusion_matrix(
        cm.astype('float') / cm.sum(axis=1)[:, np.newaxis],
        ['Not Speaking', 'Speaking'],
        os.path.join(args.output_dir, 'confusion_matrix_norm.png'),
        normalize=True,
    )
    
    # ROC curve
    plot_roc_curve(labels, probs, os.path.join(args.output_dir, 'roc_curve.png'))
    
    # Precision-recall curve
    plot_precision_recall(labels, probs, os.path.join(args.output_dir, 'pr_curve.png'))
    
    # Attention visualization (sample)
    if args.save_attention:
        print("\n[Attention] Generating attention visualizations...")
        # This would require actual face crop images and video data
        # Placeholder for the functionality
        print("  (Requires video data - skipped in batch evaluation)")
    
    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
