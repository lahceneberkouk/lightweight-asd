"""
Cross-Modal Attention and Temporal Fusion Modules

Implements cross-modal attention mechanisms for audio-visual fusion
and temporal modeling for active speaker detection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention module for audio-visual feature fusion.
    
    Allows visual features to attend to audio features and vice versa,
    creating better aligned audio-visual representations.
    
    Args:
        d_model: Dimension of input features (default: 256)
        n_heads: Number of attention heads (default: 4)
        dropout: Dropout probability (default: 0.1)
    """
    def __init__(self, d_model=256, n_heads=4, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)
        
        # Linear projections for Q, K, V
        self.visual_to_q = nn.Linear(d_model, d_model)
        self.visual_to_k = nn.Linear(d_model, d_model)
        self.visual_to_v = nn.Linear(d_model, d_model)
        
        self.audio_to_q = nn.Linear(d_model, d_model)
        self.audio_to_k = nn.Linear(d_model, d_model)
        self.audio_to_v = nn.Linear(d_model, d_model)
        
        self.out_proj_visual = nn.Linear(d_model, d_model)
        self.out_proj_audio = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.norm_visual = nn.LayerNorm(d_model)
        self.norm_audio = nn.LayerNorm(d_model)
        
        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, visual, audio):
        """
        Args:
            visual: Visual features (B, T, D)
            audio: Audio features (B, T, D)
        
        Returns:
            fused_visual: Visual features attended by audio (B, T, D)
            fused_audio: Audio features attended by visual (B, T, D)
        """
        B, T, D = visual.shape
        
        # Visual attends to Audio
        Q_v = self.visual_to_q(visual).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K_a = self.audio_to_k(audio).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V_a = self.audio_to_v(audio).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        attn_va = torch.matmul(Q_v, K_a.transpose(-2, -1)) / self.scale
        attn_va = F.softmax(attn_va, dim=-1)
        attn_va = self.dropout(attn_va)
        
        out_va = torch.matmul(attn_va, V_a).transpose(1, 2).contiguous().view(B, T, D)
        out_va = self.out_proj_visual(out_va)
        fused_visual = self.norm_visual(visual + out_va)
        
        # Audio attends to Visual
        Q_a = self.audio_to_q(audio).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K_v = self.visual_to_k(visual).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V_v = self.visual_to_v(visual).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        attn_av = torch.matmul(Q_a, K_v.transpose(-2, -1)) / self.scale
        attn_av = F.softmax(attn_av, dim=-1)
        attn_av = self.dropout(attn_av)
        
        out_av = torch.matmul(attn_av, V_v).transpose(1, 2).contiguous().view(B, T, D)
        out_av = self.out_proj_audio(out_av)
        fused_audio = self.norm_audio(audio + out_av)
        
        return fused_visual, fused_audio


class TemporalFusionModule(nn.Module):
    """
    Temporal fusion module that captures both short-term and long-term
    temporal dependencies in audio-visual features.
    
    Uses a combination of 1D convolutions for local context and
    bidirectional GRU for global temporal modeling.
    
    Args:
        d_model: Feature dimension (default: 256)
        hidden_dim: GRU hidden dimension (default: 256)
        num_layers: Number of GRU layers (default: 2)
        dropout: Dropout probability (default: 0.1)
    """
    def __init__(self, d_model=256, hidden_dim=256, num_layers=2, dropout=0.1):
        super().__init__()
        
        # Local temporal modeling with depthwise separable convolutions
        self.local_conv = nn.Sequential(
            # Depthwise separable conv for efficiency
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2, groups=d_model),
            nn.Conv1d(d_model, d_model, kernel_size=1),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        # Global temporal modeling with bidirectional GRU
        self.temporal_gru = nn.GRU(
            input_size=d_model,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Fusion of local and global features
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),  # concat local + global
            nn.LayerNorm(d_model * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        
        self.norm = nn.LayerNorm(d_model * 2)
        self._reset_parameters()
    
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        """
        Args:
            x: Input features (B, T, D)
        
        Returns:
            fused: Temporally fused features (B, T, D*2)
        """
        B, T, D = x.shape
        
        # Local temporal features (conv needs B, D, T)
        local_feat = self.local_conv(x.transpose(1, 2)).transpose(1, 2)  # B, T, D
        
        # Global temporal features
        global_feat, _ = self.temporal_gru(x)  # B, T, D*2
        
        # Upsample local features to match global if needed
        if local_feat.shape[-1] != global_feat.shape[-1]:
            local_feat = F.linear(local_feat, torch.eye(global_feat.shape[-1], local_feat.shape[-1], device=local_feat.device))
        
        # Concatenate and fuse
        combined = torch.cat([local_feat, global_feat], dim=-1)  # B, T, D*4
        fused = self.fusion(combined)  # B, T, D*2
        
        return self.norm(fused)


class SimpleTemporalModule(nn.Module):
    """
    Lightweight temporal module using only 1D convolutions.
    Faster than GRU-based module for real-time inference.
    
    Args:
        d_model: Feature dimension
        dropout: Dropout probability
    """
    def __init__(self, d_model=256, dropout=0.1):
        super().__init__()
        
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=3, padding=1, groups=d_model),
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=1),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=3, padding=2, dilation=2, groups=d_model * 2),
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=1),
            nn.BatchNorm1d(d_model * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=3, padding=4, dilation=4, groups=d_model * 2),
            nn.Conv1d(d_model * 2, d_model * 2, kernel_size=1),
            nn.BatchNorm1d(d_model * 2),
        )
        self.norm = nn.LayerNorm(d_model * 2)
        self.activation = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        Args:
            x: (B, T, D)
        
        Returns:
            (B, T, D*2)
        """
        out = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        out = self.norm(out)
        return self.activation(out)
