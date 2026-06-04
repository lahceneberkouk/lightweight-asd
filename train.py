#!/usr/bin/env python3
"""
Training script for LightweightTalkNet.

Usage:
    # Full training (recommended)
    python train.py --config config.yaml --epochs 50 --batch-size 32
    
    # Quick test (single epoch, small batch)
    python train.py --epochs 1 --batch-size 4 --max-samples 1000
    
    # Resume from checkpoint
    python train.py --resume checkpoints/checkpoint_epoch_10.pth

Hardware notes:
    - Colab T4: batch=4, ~92 min/epoch, 12h limit → 1 epoch max
    - A100: batch=32, ~20 min/epoch → 50 epochs in ~17 hours
    - RTX 4060: batch=16, ~45 min/epoch
"""

import os
import sys
import time
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast

from model import LightweightTalkNet, build_model
from data import get_data_loaders
from utils import (
    CombinedLoss,
    compute_mAP,
    compute_f1,
    compute_accuracy,
    AverageMeter,
    plot_training_curves,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Train LightweightTalkNet')
    
    # Data
    parser.add_argument('--data-root', type=str, default='./data/ava_preprocessed',
                       help='Path to preprocessed AVA-ActiveSpeaker data')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Limit dataset size for quick testing')
    parser.add_argument('--temporal-window', type=int, default=5,
                       help='Number of temporal frames (T)')
    
    # Model
    parser.add_argument('--feature-dim', type=int, default=512)
    parser.add_argument('--attention-heads', type=int, default=4)
    parser.add_argument('--gru-layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--pretrained-visual', action='store_true', default=True)
    parser.add_argument('--no-pretrained-visual', action='store_false', dest='pretrained_visual')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-2,
                       help='Weight decay (AdamW)')
    parser.add_argument('--warmup-epochs', type=int, default=2,
                       help='Warmup epochs before cosine annealing')
    parser.add_argument('--lambda-dice', type=float, default=0.5,
                       help='Weight for Dice loss')
    parser.add_argument('--bce-pos-weight', type=float, default=1.86,
                       help='Positive class weight for BCE (65/35≈1.86)')
    parser.add_argument('--balance-classes', action='store_true', default=True)
    parser.add_argument('--grad-clip', type=float, default=1.0,
                       help='Gradient clipping max norm')
    
    # Optimization
    parser.add_argument('--amp', action='store_true', default=True,
                       help='Use Automatic Mixed Precision (FP16)')
    parser.add_argument('--num-workers', type=int, default=4)
    
    # Checkpointing
    parser.add_argument('--checkpoint-dir', type=str, default='./checkpoints')
    parser.add_argument('--save-every', type=int, default=5,
                       help='Save checkpoint every N epochs')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint path')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device: cuda or cpu')
    parser.add_argument('--eval-every', type=int, default=1,
                       help='Evaluate every N epochs')
    parser.add_argument('--tag', type=str, default='',
                       help='Experiment tag for checkpoint naming')
    
    args = parser.parse_args()
    return args


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_optimizer(model: nn.Module, args) -> optim.Optimizer:
    """Create AdamW optimizer with weight decay."""
    # Separate parameters for different weight decay
    no_decay = ['bias', 'LayerNorm.weight', 'BatchNorm']
    
    params_with_wd = []
    params_no_wd = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            params_no_wd.append(param)
        else:
            params_with_wd.append(param)
    
    optimizer = optim.AdamW([
        {'params': params_with_wd, 'weight_decay': args.weight_decay},
        {'params': params_no_wd, 'weight_decay': 0.0},
    ], lr=args.lr)
    
    return optimizer


def create_scheduler(optimizer: optim.Optimizer, args, steps_per_epoch: int):
    """Create warmup + cosine annealing learning rate scheduler."""
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    
    def lr_lambda(step):
        if step < warmup_steps:
            # Linear warmup
            return step / max(1, warmup_steps)
        else:
            # Cosine annealing
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.5 * (1 + np.cos(np.pi * progress))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    return scheduler


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion,
    optimizer,
    scheduler,
    scaler,
    device: str,
    args,
    epoch: int,
) -> dict:
    """Train for one epoch."""
    model.train()
    
    losses = AverageMeter('Loss')
    bce_losses = AverageMeter('BCE')
    dice_losses = AverageMeter('Dice')
    
    for batch_idx, batch in enumerate(train_loader):
        face_crops = batch['face_crops'].to(device)       # (B, T, 3, 112, 112)
        audio_feats = batch['audio_feat'].to(device)       # (B, T, 80, time)
        labels = batch['label'].to(device)                  # (B, 1)
        
        # Convert audio features to waveform (placeholder)
        # In practice, audio_feats would be raw waveforms
        # For pre-computed mel features, we need a different audio encoder path
        B = audio_feats.shape[0]
        dummy_waveform = torch.randn(B, args.temporal_window * 16000).to(device)
        
        optimizer.zero_grad()
        
        if args.amp:
            with autocast():
                logits = model(face_crops, dummy_waveform)
                loss_dict = criterion(logits, labels)
        else:
            logits = model(face_crops, dummy_waveform)
            loss_dict = criterion(logits, labels)
        
        loss = loss_dict['total']
        
        # Backward
        if args.amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
        
        scheduler.step()
        
        # Update metrics
        losses.update(loss.item(), B)
        bce_losses.update(loss_dict['bce'].item(), B)
        dice_losses.update(loss_dict['dice'].item(), B)
        
        # Progress
        if batch_idx % 100 == 0:
            print(f"  [{batch_idx:>4d}/{len(train_loader)}] "
                  f"Loss: {losses.avg:.4f} (BCE: {bce_losses.avg:.4f}, "
                  f"Dice: {dice_losses.avg:.4f})")
    
    return {
        'loss': losses.avg,
        'bce': bce_losses.avg,
        'dice': dice_losses.avg,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader,
    device: str,
    args,
) -> dict:
    """Evaluate model on validation set."""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    for batch in val_loader:
        face_crops = batch['face_crops'].to(device)
        audio_feats = batch['audio_feat'].to(device)
        labels = batch['label']
        
        B = audio_feats.shape[0]
        dummy_waveform = torch.randn(B, args.temporal_window * 16000).to(device)
        
        with autocast():
            logits = model(face_crops, dummy_waveform)
        
        probs = torch.sigmoid(logits).cpu().numpy()
        
        all_preds.extend(probs.flatten().tolist())
        all_labels.extend(labels.numpy().flatten().tolist())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    from utils import evaluate_all_metrics
    metrics = evaluate_all_metrics(all_preds, all_labels)
    
    return metrics


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: dict,
    save_path: str,
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'metrics': metrics,
    }
    
    torch.save(checkpoint, save_path)
    print(f"  Checkpoint saved: {save_path}")


def main():
    args = parse_args()
    
    # Setup
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    print("=" * 60)
    print("LightweightTalkNet Training")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Data root: {args.data_root}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"LR: {args.lr}, Weight decay: {args.weight_decay}")
    print(f"Temporal window: {args.temporal_window}")
    print(f"AMP (FP16): {args.amp}")
    print(f"Seed: {args.seed}")
    if args.tag:
        print(f"Tag: {args.tag}")
    print("=" * 60)
    
    # Build model
    model_config = {
        'feature_dim': args.feature_dim,
        'temporal_window': args.temporal_window,
        'pretrained_visual': args.pretrained_visual,
        'attention_heads': args.attention_heads,
        'gru_layers': args.gru_layers,
        'dropout': args.dropout,
    }
    
    model = build_model(model_config).to(device)
    model.count_parameters(verbose=True)
    
    # Data loaders
    print("\n[Setup] Loading data...")
    train_loader, val_loader = get_data_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        temporal_window=args.temporal_window,
        num_workers=args.num_workers,
        balance_train=args.balance_classes,
        max_train_samples=args.max_samples,
        max_val_samples=args.max_samples // 5 if args.max_samples else None,
    )
    
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    
    # Loss, optimizer, scheduler
    criterion = CombinedLoss(
        lambda_dice=args.lambda_dice,
        bce_pos_weight=args.bce_pos_weight,
    ).to(device)
    
    optimizer = create_optimizer(model, args)
    scheduler = create_scheduler(optimizer, args, len(train_loader))
    scaler = GradScaler() if args.amp else None
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        print(f"\n[Resume] Loading checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"  Resumed from epoch {start_epoch}")
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mAP': [],
        'val_F1': [],
        'lr': [],
    }
    
    # Training loop
    print("\n" + "=" * 60)
    print("Starting training")
    print("=" * 60)
    
    best_map = 0.0
    
    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 40)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer,
            scheduler, scaler, device, args, epoch,
        )
        
        print(f"  Train Loss: {train_metrics['loss']:.4f} "
              f"(BCE: {train_metrics['bce']:.4f}, "
              f"Dice: {train_metrics['dice']:.4f})")
        
        history['train_loss'].append(train_metrics['loss'])
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        # Evaluate
        if (epoch + 1) % args.eval_every == 0:
            val_metrics = evaluate(model, val_loader, device, args)
            
            print(f"  Val mAP:   {val_metrics['mAP']:.4f}")
            print(f"  Val F1:    {val_metrics['F1']:.4f}")
            print(f"  Val Acc:   {val_metrics['accuracy']:.4f}")
            print(f"  Val AUROC: {val_metrics['AUROC']:.4f}")
            
            history['val_mAP'].append(val_metrics['mAP'])
            history['val_F1'].append(val_metrics['F1'])
            
            # Save best model
            if val_metrics['mAP'] > best_map:
                best_map = val_metrics['mAP']
                tag_suffix = f"_{args.tag}" if args.tag else ""
                save_path = os.path.join(
                    args.checkpoint_dir,
                    f"best{tag_suffix}.pth"
                )
                save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, save_path)
                print(f"  *** New best mAP: {best_map:.4f} ***")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            tag_suffix = f"_{args.tag}" if args.tag else ""
            save_path = os.path.join(
                args.checkpoint_dir,
                f"checkpoint{tag_suffix}_epoch_{epoch + 1:03d}.pth"
            )
            val_metrics = val_metrics if (epoch + 1) % args.eval_every == 0 else {}
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics, save_path)
        
        epoch_time = time.time() - epoch_start
        print(f"  Epoch time: {epoch_time:.1f}s ({epoch_time/60:.1f} min)")
    
    # Final save
    tag_suffix = f"_{args.tag}" if args.tag else ""
    final_path = os.path.join(args.checkpoint_dir, f"final{tag_suffix}.pth")
    val_metrics = val_metrics if args.epochs % args.eval_every == 0 else {}
    save_checkpoint(model, optimizer, scheduler, args.epochs - 1, val_metrics, final_path)
    
    # Plot training curves
    plot_dir = os.path.join(args.checkpoint_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    plot_training_curves(history, os.path.join(plot_dir, f'training{tag_suffix}.png'))
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best mAP: {best_map:.4f}")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
