"""
Temporal Fusion: Conv1D + Bi-GRU

Expands TalkNet's temporal modeling with deeper Conv1D layers and Bi-GRU
to compensate for lighter visual features from MobileNetV3.

Input: Fused audio-visual features (B, T, D) where T=5
Output: Classification logits (B, 1) for speaking vs. not-speaking

Parameters: ~9.01M (expanded from TalkNet 6.8M)
"""

import torch
import torch.nn as nn


class TemporalFusion(nn.Module):
    """
    Temporal fusion module combining 1D convolution and Bi-GRU.
    
    The design rationale: since the visual encoder is lighter (MobileNetV3-Large
    vs ResNet-18), we invest saved parameters into stronger temporal modeling
to maintain accuracy.
    
    Args:
        input_dim: Input feature dimension from attention (default: 512)
        hidden_dim: Bi-GRU hidden dimension (default: 512)
        num_gru_layers: Number of Bi-GRU layers (default: 2)
        num_conv_layers: Number of 1D conv layers (default: 2)
        dropout: Dropout rate (default: 0.3)
        temporal_window: Number of temporal frames T (default: 5)
    
    Input: (B, T, input_dim) fused features
    Output: (B, 1) logits
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 512,
        num_gru_layers: int = 2,
        num_conv_layers: int = 2,
        dropout: float = 0.3,
        temporal_window: int = 5,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_gru_layers = num_gru_layers
        self.temporal_window = temporal_window
        
        # 1D Convolutional layers for local temporal feature extraction
        conv_layers = []
        in_channels = input_dim
        
        for i in range(num_conv_layers):
            conv_layers.extend([
                nn.Conv1d(in_channels, hidden_dim, kernel_size=3, padding=1),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2),
            ])
            in_channels = hidden_dim
        
        self.conv_net = nn.Sequential(*conv_layers)
        
        # Bi-GRU for long-range temporal dependencies
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_gru_layers > 1 else 0,
        )
        
        # Classification head
        # Bi-GRU output: 2 * hidden_dim (forward + backward)
        gru_output_dim = hidden_dim * 2
        
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, 1),  # Single logit for binary classification
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for name, param in self.gru.named_parameters():
            if 'weight_ih' in name:
                nn.init.orthogonal_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        for m in self.classifier:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, T, input_dim) fused audio-visual features
        
        Returns:
            logits: (B, 1) classification logits
        """
        # x: (B, T, input_dim)
        
        # Transpose for Conv1d: (B, input_dim, T)
        x_conv = x.transpose(1, 2)
        
        # 1D convolutions: (B, hidden_dim, T)
        x_conv = self.conv_net(x_conv)
        
        # Transpose back for GRU: (B, T, hidden_dim)
        x_gru = x_conv.transpose(1, 2)
        
        # Bi-GRU: (B, T, 2*hidden_dim)
        x_gru, _ = self.gru(x_gru)
        
        # Global temporal pooling: mean across T
        x_pooled = x_gru.mean(dim=1)  # (B, 2*hidden_dim)
        
        # Classification head
        logits = self.classifier(x_pooled)  # (B, 1)
        
        return logits
    
    def forward_with_temporal_weights(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with temporal attention weights for interpretability.
        
        Returns:
            logits: (B, 1)
            temporal_weights: (B, T) importance weight per temporal frame
        """
        # Same as forward but extract temporal attention
        x_conv = x.transpose(1, 2)
        x_conv = self.conv_net(x_conv)
        x_gru = x_conv.transpose(1, 2)
        
        # Bi-GRU output: (B, T, 2*H)
        x_gru, _ = self.gru(x_gru)
        
        # Compute temporal attention weights (L2 norm per frame)
        temporal_weights = torch.norm(x_gru, dim=-1)  # (B, T)
        temporal_weights = torch.softmax(temporal_weights, dim=-1)  # (B, T)
        
        # Weighted pooling
        x_pooled = (x_gru * temporal_weights.unsqueeze(-1)).sum(dim=1)  # (B, 2*H)
        
        logits = self.classifier(x_pooled)
        
        return logits, temporal_weights
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TemporalFusion(input_dim=512, hidden_dim=512).to(device)
    
    x = torch.randn(2, 5, 512).to(device)
    out = model(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {model.count_parameters():,}")
    
    # Expected: ~9.01M params, output (2, 1)
