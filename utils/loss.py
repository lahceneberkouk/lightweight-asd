"""
Loss functions.

Combined BCE + Dice loss with weighting parameter lambda.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice loss for binary classification.
    
    Handles class imbalance better than BCE alone,
    which is important for ASD (65% non-speaking class).
    """
    
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, 1) logits (will be sigmoid-activated internally)
            target: (B, 1) binary labels {0, 1}
        
        Returns:
            loss: scalar Dice loss
        """
        pred_prob = torch.sigmoid(pred)
        
        pred_flat = pred_prob.view(-1)
        target_flat = target.view(-1).float()
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice


class CombinedLoss(nn.Module):
    """
    Combined BCE + Dice loss.
    
    Loss = BCE(pred, target) + lambda * Dice(pred, target)
    
    From thesis: lambda = 0.5 provides best balance between
    precision (BCE) and recall (Dice) for the imbalanced dataset.
    
    Args:
        lambda_dice: Weight for Dice loss (default: 0.5)
        bce_pos_weight: Positive class weight for BCE (default: 1.86)
                          65% negative / 35% positive ≈ 1.86
    """
    
    def __init__(self, lambda_dice: float = 0.5, bce_pos_weight: float = 1.86):
        super().__init__()
        
        self.lambda_dice = lambda_dice
        self.bce_criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([bce_pos_weight])
        )
        self.dice_criterion = DiceLoss(smooth=1.0)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        Compute combined loss.
        
        Args:
            pred: (B, 1) logits
            target: (B, 1) binary labels {0, 1}
        
        Returns:
            losses: dict with 'total', 'bce', 'dice' keys
        """
        # Ensure pos_weight is on same device
        if self.bce_criterion.pos_weight.device != pred.device:
            self.bce_criterion.pos_weight = self.bce_criterion.pos_weight.to(pred.device)
        
        bce_loss = self.bce_criterion(pred, target.float())
        dice_loss = self.dice_criterion(pred, target)
        
        total_loss = bce_loss + self.lambda_dice * dice_loss
        
        return {
            'total': total_loss,
            'bce': bce_loss.detach(),
            'dice': dice_loss.detach(),
        }


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    criterion = CombinedLoss(lambda_dice=0.5).to(device)
    
    pred = torch.randn(8, 1).to(device)
    target = torch.randint(0, 2, (8, 1)).to(device)
    
    losses = criterion(pred, target)
    
    print(f"BCE loss:  {losses['bce']:.4f}")
    print(f"Dice loss: {losses['dice']:.4f}")
    print(f"Total:     {losses['total']:.4f}")
