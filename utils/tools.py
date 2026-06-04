"""
Training utilities: checkpointing, logging, scheduling, etc.
"""

import os
import json
import torch
import logging
from pathlib import Path
from datetime import datetime


class AverageMeter:
    """
    Computes and stores the average and current value.
    Useful for tracking loss, accuracy, etc. during training.
    
    Usage:
        meter = AverageMeter()
        meter.update(val, n=batch_size)
        print(f"Average: {meter.avg}")
    """
    def __init__(self, name=''):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


def save_checkpoint(state, is_best, checkpoint_dir, filename='checkpoint.pth'):
    """
    Save training checkpoint.
    
    Args:
        state: dict containing model state_dict, optimizer state_dict, epoch, etc.
        is_best: Whether this is the best model so far
        checkpoint_dir: Directory to save checkpoints
        filename: Checkpoint filename
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = checkpoint_dir / filename
    torch.save(state, filepath)
    
    if is_best:
        best_path = checkpoint_dir / 'best_model.pth'
        torch.save(state, best_path)
        print(f"Saved best model to {best_path}")
    
    # Also save as latest
    latest_path = checkpoint_dir / 'latest_model.pth'
    torch.save(state, latest_path)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, device='cuda'):
    """
    Load checkpoint from file.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        scheduler: Optional scheduler to restore state
        device: Device to map tensors to
    
    Returns:
        start_epoch: Epoch to resume from
        best_mAP: Best mAP from checkpoint
    """
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found: {checkpoint_path}")
        return 0, 0.0
    
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    start_epoch = 0
    best_mAP = 0.0
    
    # Load optimizer state
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except:
            print("Warning: Could not load optimizer state")
    
    # Load scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        except:
            print("Warning: Could not load scheduler state")
    
    # Load epoch and metrics
    if 'epoch' in checkpoint:
        start_epoch = checkpoint['epoch'] + 1
    if 'mAP' in checkpoint:
        best_mAP = checkpoint['mAP']
    if 'best_mAP' in checkpoint:
        best_mAP = checkpoint['best_mAP']
    
    print(f"Resumed from epoch {start_epoch}, best mAP: {best_mAP:.4f}")
    
    return start_epoch, best_mAP


def setup_logger(log_dir, log_file='train.log', level=logging.INFO):
    """
    Setup logger that writes to both file and console.
    
    Args:
        log_dir: Directory for log file
        log_file: Log filename
        level: Logging level
    
    Returns:
        logger: logging.Logger instance
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger('ASD')
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # File handler
    fh = logging.FileHandler(log_dir / log_file)
    fh.setLevel(level)
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)
    
    # Formatter
    formatter = logging.Formatter(
        '[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


class WarmupCosineScheduler:
    """
    Learning rate scheduler with linear warmup and cosine annealing.
    
    Args:
        optimizer: PyTorch optimizer
        warmup_epochs: Number of warmup epochs
        total_epochs: Total training epochs
        min_lr: Minimum learning rate
        warmup_start_lr: Initial warmup learning rate
    """
    def __init__(self, optimizer, warmup_epochs=3, total_epochs=30,
                 min_lr=1e-6, warmup_start_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        self.base_lr = optimizer.param_groups[0]['lr']
        self.current_epoch = 0
    
    def step(self, epoch=None):
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.current_epoch / self.warmup_epochs
            lr = self.warmup_start_lr + (self.base_lr - self.warmup_start_lr) * alpha
        else:
            # Cosine annealing
            progress = (self.current_epoch - self.warmup_epochs) / (
                self.total_epochs - self.warmup_epochs
            )
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (
                1 + torch.cos(torch.tensor(progress * 3.14159))
            )
            lr = float(lr)
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr
    
    def get_lr(self):
        return self.optimizer.param_groups[0]['lr']


class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Stops training when validation metric stops improving.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as improvement
        mode: 'max' for metrics where higher is better (mAP), 'min' for loss
    """
    def __init__(self, patience=5, min_delta=1e-4, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = None
        self.early_stop = False
    
    def __call__(self, value):
        if self.best_value is None:
            self.best_value = value
            return False
        
        if self.mode == 'max':
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta
        
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


def count_parameters(model):
    """Count trainable parameters in millions."""
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total / 1e6


def print_model_summary(model):
    """Print a summary of the model architecture."""
    print("\n" + "=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    
    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:.2f}M")
    
    # Count by component
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters() if p.requires_grad)
        if params > 0:
            print(f"  {name}: {params/1e6:.3f}M params")
    
    print("=" * 60 + "\n")


def get_device():
    """Get the best available device."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU (GPU not available)")
    
    return device
