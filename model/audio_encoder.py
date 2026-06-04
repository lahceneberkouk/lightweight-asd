"""
Audio Encoder: 2D CNN + Mel-Spectrogram

Replaces TalkNet's 1D CNN + MFCC with a 2D CNN over mel-spectrogram features,
capturing richer spectral-temporal patterns.

Input: Raw audio waveform (B, T*sr) or pre-computed mel-spectrogram
Output: Audio features (B, T, D) = (B, 5, 512)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T


class CNN2DMelAudioEncoder(nn.Module):
    """
    2D CNN audio encoder over mel-spectrogram features.
    
    Args:
        sample_rate: Audio sample rate (default: 16000)
        n_mels: Number of mel frequency bins (default: 80)
        n_fft: FFT size (default: 512)
        hop_length: Hop length for STFT (default: 160)
        feature_dim: Output feature dimension (default: 512)
        temporal_window: Number of temporal frames (default: 5)
    
    Input: Raw audio waveform (B, T*sr) or mel-spectrogram (B, T, n_mels, time)
    Output: (B, T, D) audio features
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 512,
        hop_length: int = 160,
        feature_dim: int = 512,
        temporal_window: int = 5,
    ):
        super().__init__()
        
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.feature_dim = feature_dim
        self.temporal_window = temporal_window
        
        # Mel-spectrogram transform
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
            normalized=True,
        )
        
        # Log compression with epsilon for numerical stability
        self.log_eps = 1e-6
        
        # 2D CNN over mel-spectrogram: (B, 1, n_mels, time_frames)
        self.conv_net = nn.Sequential(
            # Block 1: (1, 80, T) -> (32, 40, T/2)
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            # Block 2: (32, 40, T/2) -> (64, 20, T/4)
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            # Block 3: (64, 20, T/4) -> (128, 10, T/8)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            # Block 4: (128, 10, T/8) -> (256, 5, T/16)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
        )
        
        # Calculate the flattened feature size after conv_net
        # After 4 maxpool2d with stride 2: spatial dims reduced by 16
        # n_mels=80 -> 80/16 = 5
        self.conv_output_h = n_mels // 16  # = 5
        self.conv_output_c = 256
        
        # Global average pooling over frequency dimension, then project
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))  # Pool H dimension to 1
        
        # Temporal aggregation: conv_output_c channels over time
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(self.conv_output_c, feature_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    
    def compute_mel_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Compute mel-spectrogram from raw waveform.
        
        Args:
            waveform: (B, samples) raw audio waveform
        
        Returns:
            mel_spec: (B, n_mels, time_frames) log mel-spectrogram
        """
        # waveform: (B, samples)
        mel_spec = self.mel_transform(waveform)  # (B, n_mels, time_frames)
        mel_spec = torch.log(mel_spec + self.log_eps)
        return mel_spec
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            waveform: (B, samples) raw audio waveform
                     Expected: ~T*sr samples for T temporal frames
        
        Returns:
            features: (B, T, D) audio features
        """
        B = waveform.shape[0]
        
        # Compute mel-spectrogram: (B, n_mels, time_frames)
        mel_spec = self.compute_mel_spectrogram(waveform)
        
        # The mel-spectrogram spans all T frames
        # We need to split it into T temporal chunks
        time_frames = mel_spec.shape[-1]
        
        # Split into T chunks along time dimension
        chunk_size = time_frames // self.temporal_window
        
        # Pad if necessary
        if chunk_size * self.temporal_window < time_frames:
            pad_len = chunk_size * self.temporal_window - time_frames
            mel_spec = F.pad(mel_spec, (0, pad_len), mode='constant', value=0)
            time_frames = mel_spec.shape[-1]
            chunk_size = time_frames // self.temporal_window
        
        # Reshape: (B, n_mels, T, chunk_size)
        mel_spec = mel_spec[:, :, :chunk_size * self.temporal_window]
        mel_spec = mel_spec.view(B, self.n_mels, self.temporal_window, chunk_size)
        
        # Process each temporal frame
        features_list = []
        for t in range(self.temporal_window):
            # Extract mel chunk for frame t: (B, n_mels, chunk_size)
            mel_t = mel_spec[:, :, t, :]  # (B, n_mels, chunk_size)
            
            # Add channel dimension: (B, 1, n_mels, chunk_size)
            mel_t = mel_t.unsqueeze(1)
            
            # ConvNet: (B, 1, n_mels, chunk) -> (B, 256, 5, chunk/16)
            conv_out = self.conv_net(mel_t)
            
            # Pool frequency dimension: (B, 256, 1, chunk/16)
            pooled = self.freq_pool(conv_out)
            
            # Mean over time: (B, 256, 1, 1) -> (B, 256)
            feat = pooled.mean(dim=[2, 3])  # (B, 256)
            features_list.append(feat)
        
        # Stack temporal frames: (B, T, 256)
        features = torch.stack(features_list, dim=1)
        
        # Transpose for 1D conv: (B, 256, T)
        features = features.transpose(1, 2)
        
        # Temporal conv: (B, 256, T) -> (B, D, T)
        features = self.temporal_conv(features)
        
        # Transpose back: (B, T, D)
        features = features.transpose(1, 2)
        
        return features
    
    def forward_from_mel(self, mel_spec: torch.Tensor) -> torch.Tensor:
        """
        Forward from pre-computed mel-spectrogram.
        
        Args:
            mel_spec: (B, T, n_mels, time_per_frame) batched mel chunks
        
        Returns:
            features: (B, T, D) audio features
        """
        B, T, n_mels, time_per_frame = mel_spec.shape
        
        features_list = []
        for t in range(T):
            mel_t = mel_spec[:, t, :, :]  # (B, n_mels, time_per_frame)
            mel_t = mel_t.unsqueeze(1)  # (B, 1, n_mels, time_per_frame)
            
            conv_out = self.conv_net(mel_t)
            pooled = self.freq_pool(conv_out)
            feat = pooled.mean(dim=[2, 3])  # (B, 256)
            features_list.append(feat)
        
        features = torch.stack(features_list, dim=1)  # (B, T, 256)
        features = features.transpose(1, 2)  # (B, 256, T)
        features = self.temporal_conv(features)  # (B, D, T)
        features = features.transpose(1, 2)  # (B, T, D)
        
        return features
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN2DMelAudioEncoder(feature_dim=512).to(device)
    
    # Test with 5 frames * 16000 samples/frame = 80000 samples
    x = torch.randn(2, 80000).to(device)
    out = model(x)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {model.count_parameters():,}")
    
    # Expected: ~350K params, output (2, 5, 512)
