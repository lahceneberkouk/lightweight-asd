"""
Visualization utilities.

- Attention heatmap overlay on face crops
- Training curve plotting
- Confusion matrix visualization
"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import torch


class AttentionVisualizer:
    """
    Real-time attention visualization for deployment and defense demos.
    
    Extracts attention weights from the bidirectional cross-modal attention
    and overlays them on face crops as heatmaps.
    
    Latency impact: +2.3 ms per frame (acceptable for demo, disable for production)
    """
    
    def __init__(self, alpha: float = 0.5, colormap: int = cv2.COLORMAP_JET):
        self.alpha = alpha
        self.colormap = colormap
    
    def create_attention_heatmap(
        self,
        attention_weights: torch.Tensor,
        face_size: int = 112,
    ) -> np.ndarray:
        """
        Create attention heatmap from attention weights.
        
        Args:
            attention_weights: (T,) or (T, T) attention weights
            face_size: Size of face crop
        
        Returns:
            heatmap: (face_size, face_size, 3) BGR heatmap
        """
        if attention_weights.dim() == 2:
            # Average over query dimension: (T, T) -> (T,)
            weights = attention_weights.mean(dim=0).cpu().numpy()
        else:
            weights = attention_weights.cpu().numpy()
        
        # Normalize to [0, 1]
        weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)
        
        # Resize to face_size x face_size
        weights_resized = cv2.resize(
            weights.reshape(1, -1),
            (face_size, face_size),
            interpolation=cv2.INTER_LINEAR,
        )
        
        # Apply colormap
        weights_uint8 = (weights_resized * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(weights_uint8, self.colormap)
        
        return heatmap
    
    def overlay_attention(
        self,
        face_crop: np.ndarray,
        attention_weights: torch.Tensor,
    ) -> np.ndarray:
        """
        Overlay attention heatmap on face crop.
        
        Args:
            face_crop: (H, W, 3) BGR face crop
            attention_weights: (T,) or (T, T) attention weights
        
        Returns:
            overlay: (H, W, 3) face with attention overlay
        """
        heatmap = self.create_attention_heatmap(
            attention_weights,
            face_size=face_crop.shape[0],
        )
        
        # Resize heatmap to match face crop
        if heatmap.shape[:2] != face_crop.shape[:2]:
            heatmap = cv2.resize(heatmap, (face_crop.shape[1], face_crop.shape[0]))
        
        # Blend
        overlay = cv2.addWeighted(face_crop, 1.0 - self.alpha, heatmap, self.alpha, 0)
        
        return overlay
    
    def visualize_dual_attention(
        self,
        face_crop: np.ndarray,
        attn_a2v: torch.Tensor,
        attn_v2a: torch.Tensor,
        save_path: str | None = None,
    ) -> np.ndarray:
        """
        Create side-by-side visualization of both attention directions.
        
        Args:
            face_crop: (H, W, 3) BGR face crop
            attn_a2v: Audio-to-visual attention weights
            attn_v2a: Visual-to-audio attention weights
            save_path: Optional path to save visualization
        
        Returns:
            combined: (H, 3*W, 3) combined visualization
        """
        h, w = face_crop.shape[:2]
        
        # Original face
        face_resized = cv2.resize(face_crop, (w, h))
        
        # A2V overlay
        overlay_a2v = self.overlay_attention(face_crop, attn_a2v)
        overlay_a2v = cv2.resize(overlay_a2v, (w, h))
        
        # V2A overlay
        overlay_v2a = self.overlay_attention(face_crop, attn_v2a)
        overlay_v2a = cv2.resize(overlay_v2a, (w, h))
        
        # Combine horizontally
        combined = np.hstack([face_resized, overlay_a2v, overlay_v2a])
        
        # Add labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(combined, 'Original', (10, 30), font, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, 'Audio->Visual', (w + 10, 30), font, 0.7, (0, 255, 0), 2)
        cv2.putText(combined, 'Visual->Audio', (2 * w + 10, 30), font, 0.7, (0, 255, 0), 2)
        
        if save_path:
            cv2.imwrite(save_path, combined)
        
        return combined


def plot_training_curves(
    history: dict,
    save_path: str,
) -> None:
    """
    Plot training curves (loss, mAP, F1 over epochs).
    
    Args:
        history: dict with 'train_loss', 'val_loss', 'val_mAP', 'val_F1' lists
        save_path: Path to save figure
    """
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training History', fontsize=14, fontweight='bold')
    
    # Loss
    ax = axes[0, 0]
    ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # mAP
    ax = axes[0, 1]
    if 'val_mAP' in history:
        ax.plot(epochs, history['val_mAP'], 'g-', marker='o', label='Val mAP')
        ax.axhline(y=0.891, color='r', linestyle='--', label='TalkNet (89.1%)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('mAP')
    ax.set_title('Validation mAP')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # F1
    ax = axes[1, 0]
    if 'val_F1' in history:
        ax.plot(epochs, history['val_F1'], 'm-', marker='s', label='Val F1')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('F1 Score')
    ax.set_title('Validation F1')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Learning rate
    ax = axes[1, 1]
    if 'lr' in history:
        ax.plot(epochs, history['lr'], 'c-', label='Learning Rate')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('LR')
    ax.set_title('Learning Rate Schedule')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to {save_path}")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save_path: str,
    normalize: bool = False,
) -> None:
    """
    Plot confusion matrix.
    
    Args:
        cm: (2, 2) confusion matrix
        class_names: List of class names
        save_path: Path to save figure
        normalize: Whether to normalize values
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title='Confusion Matrix',
        ylabel='True label',
        xlabel='Predicted label',
    )
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], '.2f' if normalize else 'd'),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    print("Testing visualization utilities...")
    
    # Test attention visualizer
    vis = AttentionVisualizer()
    
    dummy_face = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
    dummy_attn = torch.softmax(torch.randn(5), dim=0)
    
    overlay = vis.overlay_attention(dummy_face, dummy_attn)
    print(f"Overlay shape: {overlay.shape}")
    
    # Test training curves
    history = {
        'train_loss': [1.0, 0.8, 0.6, 0.5, 0.4],
        'val_loss': [1.1, 0.9, 0.7, 0.65, 0.6],
        'val_mAP': [0.1, 0.3, 0.5, 0.65, 0.72],
        'val_F1': [0.05, 0.15, 0.35, 0.5, 0.6],
        'lr': [1e-4, 1e-4, 9e-5, 8e-5, 7e-5],
    }
    
    os.makedirs('outputs', exist_ok=True)
    plot_training_curves(history, 'outputs/test_training_curves.png')
    print("Training curves plot saved.")
