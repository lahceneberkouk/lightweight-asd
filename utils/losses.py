"""
Loss functions for active speaker detection training.

Includes:
    - SyncNetLoss: Contrastive loss for audio-visual synchronization
    - DistillationLoss: Knowledge distillation from teacher to student
    - FocalLoss: Down-weights easy examples
    - LabelSmoothingBCE: BCE with label smoothing for regularization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice loss for binary classification with logits input."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(pred)
        pred_flat = pred_prob.view(-1)
        target_flat = target.view(-1).float()

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class SyncNetLoss(nn.Module):
    """
    Contrastive loss for audio-visual synchronization.
    
    Minimizes cosine distance for positive (synced) pairs and
    maximizes for negative (unsynced) pairs.
    
    Args:
        margin: Margin for negative pairs (default: 0.5)
    """
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(self, vis_embed, aud_embed, label):
        """
        Args:
            vis_embed: Visual embeddings (B, D)
            aud_embed: Audio embeddings (B, D)
            label: 1 for synced, 0 for unsynced (B,)
        
        Returns:
            loss: scalar
        """
        # L2 normalize
        vis_embed = F.normalize(vis_embed, p=2, dim=1)
        aud_embed = F.normalize(aud_embed, p=2, dim=1)
        
        # Cosine distance
        cos_dist = 1 - F.cosine_similarity(vis_embed, aud_embed, dim=1)
        
        # Contrastive loss
        pos_loss = label * cos_dist.pow(2)
        neg_loss = (1 - label) * torch.clamp(self.margin - cos_dist, min=0).pow(2)
        loss = (pos_loss + neg_loss).mean() / 2.0
        
        return loss


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss combining hard and soft targets.
    
    Trains a student model using both:
        1. Hard labels (ground truth)
        2. Soft targets (teacher predictions with temperature)
    
    Args:
        alpha: Weight for soft loss (1-alpha for hard loss)
        temperature: Temperature for softening teacher predictions
    """
    def __init__(self, alpha=0.7, temperature=2.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.bce = nn.BCELoss()
    
    def forward(self, student_logits, teacher_logits, labels):
        """
        Args:
            student_logits: Student predictions (B,)
            teacher_logits: Teacher predictions (B,) - detached
            labels: Ground truth labels (B,)
        
        Returns:
            loss: scalar
        """
        # Hard loss (BCE with ground truth)
        hard_loss = self.bce(student_logits, labels)
        
        # Soft loss (KL divergence with teacher)
        # Apply temperature scaling
        student_soft = torch.sigmoid(student_logits / self.temperature)
        teacher_soft = torch.sigmoid(teacher_logits / self.temperature).detach()
        
        soft_loss = F.binary_cross_entropy(
            student_soft, teacher_soft
        ) * (self.temperature ** 2)
        
        # Combine
        loss = (1 - self.alpha) * hard_loss + self.alpha * soft_loss
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss for imbalanced classification.
    
    Down-weights easy examples and focuses on hard negatives.
    Useful when active speakers are rare in the dataset.
    
    Args:
        alpha: Weighting factor (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: 'mean' or 'sum'
    """
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Raw logits (B,)
            targets: Binary labels (B,)
        
        Returns:
            loss: scalar
        """
        bce_loss = self.bce(inputs, targets)
        probs = torch.sigmoid(inputs)
        
        # Focal weighting
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        # Alpha weighting
        alpha_weight = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        loss = alpha_weight * focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class LabelSmoothingBCE(nn.Module):
    """
    Binary Cross Entropy with label smoothing.
    
    Prevents overconfidence by smoothing labels:
        1 -> 1 - smoothing
        0 -> smoothing
    
    Args:
        smoothing: Smoothing factor (default: 0.1)
    """
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.bce = nn.BCELoss()
    
    def forward(self, preds, targets):
        """
        Args:
            preds: Predicted probabilities (B,)
            targets: Binary labels (B,)
        
        Returns:
            loss: scalar
        """
        # Smooth labels
        smoothed_targets = targets * (1 - self.smoothing) + self.smoothing / 2
        
        # Clamp for stability
        preds = torch.clamp(preds, min=1e-7, max=1 - 1e-7)
        
        return self.bce(preds, smoothed_targets)


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss.
    """
    def __init__(self, lambda_dice: float = 0.5, bce_pos_weight: float = 1.86):
        super().__init__()
        self.lambda_dice = lambda_dice
        self.register_buffer("pos_weight", torch.tensor([bce_pos_weight], dtype=torch.float32))
        self.dice_criterion = DiceLoss(smooth=1.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        target = target.float()
        bce_loss = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=self.pos_weight
        )
        dice_loss = self.dice_criterion(pred, target)
        total_loss = bce_loss + self.lambda_dice * dice_loss

        return {
            "total": total_loss,
            "bce": bce_loss.detach(),
            "dice": dice_loss.detach(),
        }
