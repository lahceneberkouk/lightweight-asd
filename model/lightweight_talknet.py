"""
LightweightTalkNet: Complete Model

Lightweight active speaker detection model with:
- MobileNetV3-Large visual encoder (4.2M params, -62.5% vs ResNet-18)
- 2D CNN + Mel-spectrogram audio encoder (~350K params)
- Bidirectional cross-modal attention (0.527M params) [NOVEL]
- Conv1D + Bi-GRU temporal fusion (9.01M params, +32.5% vs TalkNet)

Total: ~14.35M parameters (vs TalkNet 20.1M → -28.6%)

Reference: TalkNet (Tao et al., 2021) - https://github.com/TaoRuijie/TalkNet-ASD
"""

import torch
import torch.nn as nn

from .visual_encoder import MobileNetV3VisualEncoder
from .audio_encoder import CNN2DMelAudioEncoder
from .attention import BidirectionalCrossModalAttention
from .temporal_fusion import TemporalFusion


class LightweightTalkNet(nn.Module):
    """
    LightweightTalkNet for active speaker detection.
    
    Args:
        feature_dim: Feature dimension for all components (default: 512)
        temporal_window: Number of temporal frames T (default: 5)
        pretrained_visual: Whether to use pretrained visual encoder (default: True)
        attention_heads: Number of attention heads (default: 4)
        
    Input:
        - face_crops: (B, T, 3, 112, 112) face image crops
        - audio_waveform: (B, samples) raw audio waveform
    
    Output:
        - logits: (B, 1) classification logits
        - attention_info: dict with attention weights (if return_attention=True)
    
    Parameter breakdown:
        - Visual encoder (MobileNetV3-Large): ~4.2M
        - Audio encoder (2D CNN + Mel): ~350K
        - Bidirectional attention: ~0.527M
        - Temporal fusion (Conv1D + Bi-GRU): ~9.01M
        - Other (projections, norms): ~0.26M
        - Total: ~14.35M
    """
    
    def __init__(
        self,
        feature_dim: int = 512,
        temporal_window: int = 5,
        pretrained_visual: bool = True,
        attention_heads: int = 4,
        gru_hidden_dim: int = 512,
        gru_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.temporal_window = temporal_window
        
        # Visual encoder: MobileNetV3-Large
        self.visual_encoder = MobileNetV3VisualEncoder(
            feature_dim=feature_dim,
            pretrained=pretrained_visual,
        )
        
        # Audio encoder: 2D CNN + Mel-spectrogram
        self.audio_encoder = CNN2DMelAudioEncoder(
            sample_rate=16000,
            n_mels=80,
            feature_dim=feature_dim,
            temporal_window=temporal_window,
        )
        
        # Bidirectional cross-modal attention
        self.attention = BidirectionalCrossModalAttention(
            dim=feature_dim,
            num_heads=attention_heads,
            dropout=dropout,
        )
        
        # Temporal fusion: Conv1D + Bi-GRU
        self.temporal_fusion = TemporalFusion(
            input_dim=feature_dim,
            hidden_dim=gru_hidden_dim,
            num_gru_layers=gru_layers,
            dropout=dropout,
            temporal_window=temporal_window,
        )
        
        self._count_params()
    
    def _count_params(self):
        """Log parameter counts."""
        self.visual_params = self.visual_encoder.count_parameters()
        self.audio_params = self.audio_encoder.count_parameters()
        self.attention_params = self.attention.count_parameters()
        self.temporal_params = self.temporal_fusion.count_parameters()
        self.total_params = (
            self.visual_params + self.audio_params + 
            self.attention_params + self.temporal_params
        )
    
    def forward(
        self,
        face_crops: torch.Tensor,
        audio_input: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """
        Forward pass.
        
        Args:
            face_crops: (B, T, 3, 112, 112) face image crops
            audio_input: (B, samples) raw waveform or (B, T, n_mels, time) mel features
            return_attention: Whether to return attention weights
        
        Returns:
            logits: (B, 1) classification logits
            attention_info: dict (only if return_attention=True)
        """
        # Encode visual features
        visual_feat = self.visual_encoder(face_crops)  # (B, T, D)
        
        # Encode audio features
        if audio_input.dim() == 4:
            audio_feat = self.audio_encoder.forward_from_mel(audio_input)  # (B, T, D)
        elif audio_input.dim() == 2:
            audio_feat = self.audio_encoder(audio_input)  # (B, T, D)
        elif audio_input.dim() == 3:
            # Single mel map per sample: (B, n_mels, time) -> (B, T, n_mels, time)
            audio_input = audio_input.unsqueeze(1).repeat(1, self.temporal_window, 1, 1)
            audio_feat = self.audio_encoder.forward_from_mel(audio_input)  # (B, T, D)
        else:
            raise ValueError(
                f"Unsupported audio_input shape {tuple(audio_input.shape)}. "
                "Expected raw waveform (B, samples) or mel features "
                "(B, T, n_mels, time)/(B, n_mels, time)."
            )
        
        # Bidirectional cross-modal attention
        if return_attention:
            fused_feat, attention_info = self.attention.forward_with_attention_maps(
                audio_feat, visual_feat
            )
        else:
            fused_feat, _, _ = self.attention(audio_feat, visual_feat)
            attention_info = {}
        
        # Temporal fusion and classification
        logits = self.temporal_fusion(fused_feat)  # (B, 1)
        
        if return_attention:
            # Add temporal weights if available
            _, temporal_weights = self.temporal_fusion.forward_with_temporal_weights(fused_feat)
            attention_info['temporal_weights'] = temporal_weights
            return logits, attention_info
        
        return logits
    
    def get_attention_maps(
        self,
        face_crops: torch.Tensor,
        audio_input: torch.Tensor,
    ) -> dict:
        """
        Extract attention maps for visualization.
        
        Args:
            face_crops: (B, T, 3, 112, 112)
            audio_input: (B, samples) or (B, T, n_mels, time)
        
        Returns:
            attention_info: dict with all attention weights
        """
        self.eval()
        with torch.no_grad():
            _, attention_info = self.forward(
                face_crops, audio_input, return_attention=True
            )
        return attention_info
    
    def count_parameters(self, verbose: bool = False) -> int:
        """
        Count trainable parameters.
        
        Args:
            verbose: Print breakdown if True
        """
        if verbose:
            print(f"Parameter breakdown:")
            print(f"  Visual encoder (MobileNetV3-Large): {self.visual_params:>10,}")
            print(f"  Audio encoder (2D CNN + Mel):       {self.audio_params:>10,}")
            print(f"  Bidirectional attention:            {self.attention_params:>10,}")
            print(f"  Temporal fusion (Conv+Bi-GRU):      {self.temporal_params:>10,}")
            print(f"  Total:                              {self.total_params:>10,}")
            print(f"  vs TalkNet (20.1M):                 {self.total_params/20.1e6:>9.1%}")
        return self.total_params
    
    def freeze_visual_encoder(self):
        """Freeze visual encoder weights (for fine-tuning experiments)."""
        for param in self.visual_encoder.parameters():
            param.requires_grad = False
    
    def unfreeze_visual_encoder(self):
        """Unfreeze visual encoder weights."""
        for param in self.visual_encoder.parameters():
            param.requires_grad = True


def build_model(config: dict | None = None) -> LightweightTalkNet:
    """
    Build model from config dictionary.
    
    Args:
        config: Configuration dict. Uses defaults if None.
    
    Returns:
        model: LightweightTalkNet instance
    """
    if config is None:
        config = {}
    
    model = LightweightTalkNet(
        feature_dim=config.get('feature_dim', 512),
        temporal_window=config.get('temporal_window', 5),
        pretrained_visual=config.get('pretrained_visual', True),
        attention_heads=config.get('attention_heads', 4),
        gru_hidden_dim=config.get('gru_hidden_dim', 512),
        gru_layers=config.get('gru_layers', 2),
        dropout=config.get('dropout', 0.3),
    )
    return model


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print("=" * 60)
    print("LightweightTalkNet Model Test")
    print("=" * 60)
    
    model = LightweightTalkNet(feature_dim=512, temporal_window=5).to(device)
    model.count_parameters(verbose=True)
    
    # Test input
    B, T = 2, 5
    face_crops = torch.randn(B, T, 3, 112, 112).to(device)
    audio_waveform = torch.randn(B, T * 16000).to(device)  # 5 frames * 16kHz
    
    # Forward pass
    logits = model(face_crops, audio_waveform)
    print(f"\nInput:")
    print(f"  Face crops:     {face_crops.shape}")
    print(f"  Audio waveform: {audio_waveform.shape}")
    print(f"Output:")
    print(f"  Logits:         {logits.shape}")
    
    # With attention
    logits, attn_info = model(face_crops, audio_waveform, return_attention=True)
    print(f"\nAttention maps:")
    for k, v in attn_info.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {v.shape}")
    
    # Parameter comparison
    print(f"\nComparison:")
    print(f"  TalkNet:  20,100,000 params")
    print(f"  Ours:     {model.total_params:>10,} params")
    print(f"  Reduction: {(1 - model.total_params/20.1e6)*100:.1f}%")
