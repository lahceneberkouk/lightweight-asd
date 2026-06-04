"""
Bidirectional Cross-Modal Attention

Novel attention mechanism with two directions:
1. Audio -> Visual: Audio queries attend to visual keys/values (lip-sync detection)
2. Visual -> Audio: Visual queries attend to audio keys/values (noise rejection)

Parameters: ~0.527M
Input: Audio features (B, T, D) and Visual features (B, T, D)
Output: Fused features (B, T, D)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossAttention(nn.Module):
    """
    Single cross-attention direction.
    
    Args:
        dim: Feature dimension
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout rate (default: 0.1)
    
    Input: query (B, T, D), key (B, T, D), value (B, T, D)
    Output: attended features (B, T, D)
    """
    
    def __init__(self, dim: int = 512, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # Output projection
        self.out_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in [self.q_proj, self.k_proj, self.v_proj, self.out_proj[0]]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """
        Cross-attention forward pass.
        
        Args:
            query: (B, T, D) from source modality
            key: (B, T, D) from target modality
            value: (B, T, D) from target modality
        
        Returns:
            output: (B, T, D) attended features
        """
        B, T, D = query.shape
        
        # Project to Q, K, V
        Q = self.q_proj(query)  # (B, T, D)
        K = self.k_proj(key)    # (B, T, D)
        V = self.v_proj(value)  # (B, T, D)
        
        # Reshape for multi-head: (B, T, H, d) -> (B, H, T, d)
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, H, T, T)
        attn_weights = F.softmax(scores, dim=-1)  # (B, H, T, T)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)  # (B, H, T, d)
        
        # Concatenate heads: (B, H, T, d) -> (B, T, D)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)
        
        # Output projection
        output = self.out_proj(attn_output)
        
        return output, attn_weights


class BidirectionalCrossModalAttention(nn.Module):
    """
    Bidirectional cross-modal attention between audio and visual features.
    
    Direction 1: Audio queries attend to visual keys/values
        - Detects lip-sync: which visual regions correlate with audio
    
    Direction 2: Visual queries attend to audio keys/values  
        - Noise rejection: which audio segments correlate with visual speech
    
    Args:
        dim: Feature dimension (default: 512)
        num_heads: Number of attention heads per direction (default: 4)
        dropout: Dropout rate (default: 0.1)
    
    Input: audio_feat (B, T, D), visual_feat (B, T, D)
    Output: fused_feat (B, T, D), attention weights for both directions
    """
    
    def __init__(self, dim: int = 512, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.dim = dim
        self.num_heads = num_heads
        
        # Cross-attention: Audio -> Visual
        self.audio_to_visual = CrossAttention(dim, num_heads, dropout)
        
        # Cross-attention: Visual -> Audio
        self.visual_to_audio = CrossAttention(dim, num_heads, dropout)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        # Fusion MLP: combine both attended representations
        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        
        self.norm_fusion = nn.LayerNorm(dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.fusion_mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(
        self, audio_feat: torch.Tensor, visual_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Bidirectional cross-attention forward pass.
        
        Args:
            audio_feat: (B, T, D) audio features
            visual_feat: (B, T, D) visual features
        
        Returns:
            fused_feat: (B, T, D) fused audio-visual features
            attn_a2v: (B, H, T, T) audio-to-visual attention weights
            attn_v2a: (B, H, T, T) visual-to-audio attention weights
        """
        # Direction 1: Audio queries attend to visual keys/values
        av_attended, attn_a2v = self.audio_to_visual(
            query=audio_feat, key=visual_feat, value=visual_feat
        )
        av_attended = self.norm1(av_attended + audio_feat)  # Residual + norm
        
        # Direction 2: Visual queries attend to audio keys/values
        va_attended, attn_v2a = self.visual_to_audio(
            query=visual_feat, key=audio_feat, value=audio_feat
        )
        va_attended = self.norm2(va_attended + visual_feat)  # Residual + norm
        
        # Fusion: concatenate both directions and project
        fused = torch.cat([av_attended, va_attended], dim=-1)  # (B, T, 2D)
        fused = self.fusion_mlp(fused)  # (B, T, D)
        
        # Final residual + norm
        # Use mean of inputs as residual
        residual = (audio_feat + visual_feat) * 0.5
        fused = self.norm_fusion(fused + residual)
        
        return fused, attn_a2v, attn_v2a
    
    def forward_with_attention_maps(
        self, audio_feat: torch.Tensor, visual_feat: torch.Tensor
    ) -> tuple[torch.Tensor, dict]:
        """
        Forward with detailed attention map extraction for visualization.
        
        Returns:
            fused_feat: (B, T, D)
            attention_info: dict with attention weights and per-head statistics
        """
        fused_feat, attn_a2v, attn_v2a = self.forward(audio_feat, visual_feat)
        
        attention_info = {
            'audio_to_visual': attn_a2v,  # (B, H, T, T)
            'visual_to_audio': attn_v2a,  # (B, H, T, T)
            # Average across heads for visualization
            'audio_to_visual_avg': attn_a2v.mean(dim=1),  # (B, T, T)
            'visual_to_audio_avg': attn_v2a.mean(dim=1),  # (B, T, T)
        }
        
        return fused_feat, attention_info
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BidirectionalCrossModalAttention(dim=512, num_heads=4).to(device)
    
    audio = torch.randn(2, 5, 512).to(device)
    visual = torch.randn(2, 5, 512).to(device)
    
    fused, attn_a2v, attn_v2a = model(audio, visual)
    
    print(f"Audio input:     {audio.shape}")
    print(f"Visual input:    {visual.shape}")
    print(f"Fused output:    {fused.shape}")
    print(f"A2V attention:   {attn_a2v.shape}")
    print(f"V2A attention:   {attn_v2a.shape}")
    print(f"Parameters:      {model.count_parameters():,}")
    
    # Expected: ~0.527M params, output (2, 5, 512)
