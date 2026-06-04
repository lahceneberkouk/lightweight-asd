"""
Evaluation metrics for active speaker detection.

Implements:
- Mean Average Precision (mAP)
- F1 Score
- Accuracy
- AUROC
"""

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
)


class AverageMeter:
    """Computes and stores the average and current value."""
    
    def __init__(self, name: str = '', fmt: str = ':.4f'):
        self.name = name
        self.fmt = fmt
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
    
    def __str__(self):
        fmtstr = f'{{name}} {{avg{self.fmt}}}'
        return fmtstr.format(name=self.name, avg=self.avg)


def compute_mAP(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """
    Compute mean Average Precision.
    
    Args:
        predictions: (N,) probability scores
        targets: (N,) binary labels {0, 1}
    
    Returns:
        mAP: float in [0, 1]
    """
    if len(np.unique(targets)) < 2:
        return 0.0
    
    return average_precision_score(targets, predictions)


def compute_f1(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """
    Compute F1 score and related metrics.
    
    Args:
        predictions: (N,) probability scores
        targets: (N,) binary labels {0, 1}
        threshold: Classification threshold
    
    Returns:
        dict with 'f1', 'precision', 'recall', 'threshold'
    """
    pred_labels = (predictions >= threshold).astype(int)
    
    if len(np.unique(targets)) < 2:
        return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'threshold': threshold}
    
    f1 = f1_score(targets, pred_labels, zero_division=0)
    
    # Per-class precision/recall
    tp = ((pred_labels == 1) & (targets == 1)).sum()
    fp = ((pred_labels == 1) & (targets == 0)).sum()
    fn = ((pred_labels == 0) & (targets == 1)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'threshold': threshold,
    }


def compute_best_f1(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict:
    """
    Compute best F1 score over all thresholds.
    
    Args:
        predictions: (N,) probability scores
        targets: (N,) binary labels
    
    Returns:
        dict with best 'f1', 'precision', 'recall', 'threshold'
    """
    if len(np.unique(targets)) < 2:
        return {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'threshold': 0.5}
    
    precisions, recalls, thresholds = precision_recall_curve(targets, predictions)
    
    # Compute F1 for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    
    best_idx = np.argmax(f1_scores)
    
    return {
        'f1': float(f1_scores[best_idx]),
        'precision': float(precisions[best_idx]),
        'recall': float(recalls[best_idx]),
        'threshold': float(thresholds[min(best_idx, len(thresholds) - 1)]),
    }


def compute_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """
    Compute classification accuracy.
    
    Note: For imbalanced datasets (65% non-speaking), accuracy can be misleading
    as predicting all negatives yields ~65% accuracy. Use mAP and F1 instead.
    """
    pred_labels = (predictions >= threshold).astype(int)
    return accuracy_score(targets, pred_labels)


def compute_auroc(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> float:
    """Compute Area Under ROC Curve."""
    if len(np.unique(targets)) < 2:
        return 0.5  # Random guessing
    
    return roc_auc_score(targets, predictions)


def evaluate_all_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
) -> dict:
    """
    Compute all evaluation metrics at once.
    
    Args:
        predictions: (N,) probability scores
        targets: (N,) binary labels
    
    Returns:
        dict with all metrics
    """
    # Convert tensors to numpy if needed
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    
    predictions = predictions.flatten()
    targets = targets.flatten()
    
    f1_info = compute_f1(predictions, targets)
    best_f1_info = compute_best_f1(predictions, targets)
    
    return {
        'mAP': compute_mAP(predictions, targets),
        'F1': f1_info['f1'],
        'precision': f1_info['precision'],
        'recall': f1_info['recall'],
        'accuracy': compute_accuracy(predictions, targets),
        'AUROC': compute_auroc(predictions, targets),
        'best_F1': best_f1_info['f1'],
        'best_threshold': best_f1_info['threshold'],
    }


if __name__ == '__main__':
    # Test with synthetic data
    np.random.seed(42)
    
    # Simulate predictions for a trained model
    targets = np.random.randint(0, 2, 1000)
    predictions = np.random.beta(2, 5, 1000)  # Skewed towards 0
    predictions[targets == 1] = np.random.beta(5, 2, targets.sum())
    
    metrics = evaluate_all_metrics(predictions, targets)
    
    print("Evaluation Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
