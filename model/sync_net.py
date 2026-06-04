"""
SyncNet: Audio-Visual Synchronization Network

The foundational two-stream network from Chung & Zisserman (2016).
Learns a joint embedding between audio and visual (lip) features
using contrastive loss. Can be used for:
    - Lip sync error detection
    - Active speaker detection (by measuring AV correlation)
    - Pre-training visual features for ASD

Reference:
    Chung, J.S. & Zisserman, A. (2016). "Out of time: automated lip sync 
    in the wild." In ACCV Workshop.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SyncNet(nn.Module):
    """
    Two-stream ConvNet for audio-visual synchronization.
    
    Architecture:
        Visual Stream: Conv layers processing mouth ROI -> 512-d embedding
        Audio Stream: Conv layers processing mel spectrogram -> 512-d embedding
        Loss: Contrastive loss (similar for synced pairs, dissimilar otherwise)
    
    Args:
        input_dim: Input face crop size (default: 112)
        n_mels: Number of mel frequency bins (default: 40)
        embed_dim: Embedding dimension (default: 512)
        dropout: Dropout probability
    """
    def __init__(self, input_dim=112, n_mels=40, embed_dim=512, dropout=0.3):
        super().__init__()
        self.input_dim = input_dim
        self.n_mels = n_mels
        self.embed_dim = embed_dim
        
        # ========== Visual Stream (mouth images) ==========
        # Input: (B*T, 3, 112, 112) or (B*T, 5, 112, 112) for multi-frame
        self.visual_frontend = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 56x56
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 28x28
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 14x14
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 7x7
        )
        
        # Calculate flattened dimension
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_dim, input_dim)
            vis_flat_dim = self.visual_frontend(dummy).flatten(1).shape[1]
        
        self.visual_fc = nn.Sequential(
            nn.Linear(vis_flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, embed_dim),
        )
        
        # ========== Audio Stream (mel spectrogram) ==========
        # Input: (B, 1, n_mels, time_steps)
        self.audio_frontend = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # n_mels/2 x time/2
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # n_mels/4 x time/4
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_mels, 200)
            aud_flat_dim = self.audio_frontend(dummy).flatten(1).shape[1]
        
        self.audio_fc = nn.Sequential(
            nn.Linear(aud_flat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, embed_dim),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward_visual(self, video):
        """
        Extract visual embedding.
        
        Args:
            video: (B*T, 3, H, W) face crops
        
        Returns:
            embedding: (B*T, embed_dim)
        """
        feat = self.visual_frontend(video)
        feat = feat.flatten(1)
        feat = self.visual_fc(feat)
        feat = F.normalize(feat, p=2, dim=1)  # L2 normalize
        return feat
    
    def forward_audio(self, audio):
        """
        Extract audio embedding.
        
        Args:
            audio: (B, 1, n_mels, time_steps) mel spectrogram
        
        Returns:
            embedding: (B, embed_dim)
        """
        feat = self.audio_frontend(audio)
        feat = feat.flatten(1)
        feat = self.audio_fc(feat)
        feat = F.normalize(feat, p=2, dim=1)  # L2 normalize
        return feat
    
    def forward(self, video, audio):
        """
        Full forward pass returning both embeddings.
        
        Args:
            video: (B, T, 3, H, W) or (B*T, 3, H, W)
            audio: (B, 1, n_mels, time_steps)
        
        Returns:
            vis_embed: (B*T, embed_dim) or (B, T, embed_dim)
            aud_embed: (B, embed_dim)
        """
        if video.dim() == 5:
            B, T = video.shape[:2]
            video = video.view(B * T, *video.shape[2:])
            vis_embed = self.forward_visual(video)
            vis_embed = vis_embed.view(B, T, self.embed_dim)
        else:
            vis_embed = self.forward_visual(video)
        
        aud_embed = self.forward_audio(audio)
        return vis_embed, aud_embed
    
    def compute_similarity(self, video_embed, audio_embed):
        """
        Compute cosine similarity between visual and audio embeddings.
        Used for active speaker detection during inference.
        
        Args:
            video_embed: (B, T, embed_dim) or (B, embed_dim)
            audio_embed: (B, embed_dim)
        
        Returns:
            similarity: (B, T) or (B,)
        """
        if video_embed.dim() == 3:
            # video_embed: B, T, D
            # audio_embed: B, D -> B, 1, D
            audio_embed = audio_embed.unsqueeze(1)
            sim = F.cosine_similarity(video_embed, audio_embed, dim=-1)
        else:
            sim = F.cosine_similarity(video_embed, audio_embed, dim=-1)
        return sim
    
    def count_parameters(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total / 1e6


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for training SyncNet.
    
    Minimizes distance for positive (synced) pairs and
    maximizes distance for negative (unsynced) pairs.
    
    Args:
        margin: Margin for negative pairs (default: 0.5)
    """
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(self, vis_embed, aud_embed, label):
        """
        Args:
            vis_embed: (B, embed_dim) visual embedding
            aud_embed: (B, embed_dim) audio embedding
            label: (B,) 1 for synced, 0 for unsynced
        
        Returns:
            loss: scalar
        """
        # Euclidean distance
        dist = F.pairwise_distance(vis_embed, aud_embed, p=2)
        
        # Contrastive loss
        loss_pos = label * dist.pow(2)
        loss_neg = (1 - label) * torch.clamp(self.margin - dist, min=0).pow(2)
        loss = (loss_pos + loss_neg).mean() / 2.0
        
        return loss
