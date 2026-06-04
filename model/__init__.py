"""
LightweightTalkNet Model Package

A lightweight active speaker detection model with:
- MobileNetV3-Large visual encoder (4.2M params)
- 2D CNN + Mel-spectrogram audio encoder
- Bidirectional cross-modal attention (0.527M params)
- Conv1D + Bi-GRU temporal fusion (9.01M params)

Total: ~14.35M parameters (vs TalkNet 20.1M)
"""

from .lightweight_talknet import LightweightTalkNet
from .visual_encoder import MobileNetV3VisualEncoder
from .audio_encoder import CNN2DMelAudioEncoder
from .attention import BidirectionalCrossModalAttention
from .temporal_fusion import TemporalFusion

__all__ = [
    'LightweightTalkNet',
    'MobileNetV3VisualEncoder',
    'CNN2DMelAudioEncoder',
    'BidirectionalCrossModalAttention',
    'TemporalFusion',
]
