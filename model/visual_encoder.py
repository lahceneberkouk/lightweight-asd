"""
Visual Encoder: MobileNetV3-Large

Replaces TalkNet's ResNet-18 (11.2M params) with MobileNetV3-Large (4.2M params),
achieving a 62.5% parameter reduction in the visual encoder.

Input: Face crops (B, T, C, H, W) = (B, 5, 3, 112, 112)
Output: Visual features (B, T, D) = (B, 5, 512)
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


class MobileNetV3VisualEncoder(nn.Module):
    """
    MobileNetV3-Large-based visual encoder for face crop feature extraction.
    
    Args:
        feature_dim: Output feature dimension (default: 512)
        pretrained: Whether to use ImageNet-pretrained weights (default: True)
        freeze_bn: Whether to freeze batch norm layers (default: False)
    
    Input: (B, T, C, H, W) face crops
    Output: (B, T, D) visual features
    """
    
    def __init__(self, feature_dim: int = 512, pretrained: bool = True, freeze_bn: bool = False):
        super().__init__()
        
        self.feature_dim = feature_dim
        
        # Load MobileNetV3-Large backbone
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = mobilenet_v3_large(weights=weights)
        
        # Extract features up to the last convolutional layer
        # Remove the classifier head
        self.features = backbone.features  # Output: (B*C, 960, H//32, W//32)
        
        # Freeze batch norm if requested
        if freeze_bn:
            for m in self.modules():
                if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    m.eval()
                    for param in m.parameters():
                        param.requires_grad = False
        
        # Global average pooling + projection to feature_dim
        # MobileNetV3-Large features output 960 channels
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(
            nn.Linear(960, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        
        self._init_projection()
    
    def _init_projection(self):
        """Initialize projection layer weights."""
        nn.init.xavier_uniform_(self.projection[0].weight)
        nn.init.zeros_(self.projection[0].bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, C, H, W) face crops, typically (B, 5, 3, 112, 112)
        
        Returns:
            features: (B, T, D) visual features, D=512
        """
        B, T, C, H, W = x.shape
        
        # Merge batch and time dimensions: (B*T, C, H, W)
        x = x.view(B * T, C, H, W)
        
        # Extract features: (B*T, 960, H', W')
        x = self.features(x)
        
        # Global average pooling: (B*T, 960, 1, 1) -> (B*T, 960)
        x = self.pool(x).flatten(1)
        
        # Project to feature_dim: (B*T, D)
        x = self.projection(x)
        
        # Restore time dimension: (B, T, D)
        x = x.view(B, T, -1)
        
        return x
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    # Quick test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MobileNetV3VisualEncoder(feature_dim=512).to(device)
    
    x = torch.randn(2, 5, 3, 112, 112).to(device)  # (B, T, C, H, W)
    out = model(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {model.count_parameters():,}")
    
    # Expected: ~4.2M params, output (2, 5, 512)
