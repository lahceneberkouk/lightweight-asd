"""
Data loading utilities for LightweightTalkNet.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


FACE_KEYS = ("face_crops", "faces", "face", "video", "frames")
AUDIO_KEYS = ("audio_feat", "audio_feats", "audio", "waveform", "mel")
LABEL_KEYS = ("label", "labels", "target", "y")


def _find_first(mapping: dict, keys: tuple[str, ...]):
    for key in keys:
        if key in mapping:
            return mapping[key]
    raise KeyError(f"None of keys {keys} found in sample.")


class AVAPreprocessedDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str,
        temporal_window: int = 5,
        max_samples: int | None = None,
    ):
        self.data_root = Path(data_root)
        self.split = split
        self.temporal_window = temporal_window
        self.samples = self._discover_samples()

        if max_samples is not None:
            self.samples = self.samples[: max_samples]

        if not self.samples:
            raise FileNotFoundError(
                f"No data files found for split='{split}' under {self.data_root}. "
                "Expected .npz/.pt/.pth sample files."
            )

        self.labels = [self._read_label(path) for path in self.samples]

    def _discover_samples(self) -> list[Path]:
        patterns = ("*.npz", "*.pt", "*.pth")
        split_dir = self.data_root / self.split

        files: list[Path] = []
        if split_dir.exists():
            for pattern in patterns:
                files.extend(split_dir.rglob(pattern))
        else:
            for pattern in patterns:
                files.extend(self.data_root.glob(f"{self.split}*{pattern[1:]}"))

        return sorted(set(files))

    def _load_file(self, path: Path) -> dict:
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=True) as data:
                return {k: data[k] for k in data.files}

        sample = torch.load(path, map_location="cpu")
        if isinstance(sample, dict):
            return sample
        raise TypeError(f"Unsupported sample format in {path}; expected dict-like sample.")

    def _adjust_temporal(self, x: torch.Tensor) -> torch.Tensor:
        t = x.shape[0]
        if t > self.temporal_window:
            return x[: self.temporal_window]
        if t < self.temporal_window:
            pad = x[-1:].repeat(self.temporal_window - t, *([1] * (x.dim() - 1)))
            return torch.cat([x, pad], dim=0)
        return x

    def _prepare_face(self, face) -> torch.Tensor:
        face = torch.as_tensor(face, dtype=torch.float32)

        if face.dim() == 3:
            face = face.unsqueeze(0)

        if face.dim() != 4:
            raise ValueError(f"Unsupported face shape: {tuple(face.shape)}")

        # (T, H, W, C) -> (T, C, H, W)
        if face.shape[-1] == 3 and face.shape[1] != 3:
            face = face.permute(0, 3, 1, 2)

        if face.shape[1] != 3:
            raise ValueError(f"Face tensor must have channel dimension 3, got {tuple(face.shape)}")

        face = self._adjust_temporal(face)
        if face.max() > 1.0:
            face = face / 255.0
        return face

    def _prepare_audio(self, audio) -> torch.Tensor:
        audio = torch.as_tensor(audio, dtype=torch.float32)

        # Raw waveform: (samples,)
        if audio.dim() == 1:
            target_samples = self.temporal_window * 16000
            if audio.numel() < target_samples:
                audio = torch.nn.functional.pad(audio, (0, target_samples - audio.numel()))
            else:
                audio = audio[:target_samples]
            return audio

        # Precomputed mel: (T, n_mels, time)
        if audio.dim() == 3:
            return self._adjust_temporal(audio)

        # Single mel map: (n_mels, time) -> repeat across temporal axis
        if audio.dim() == 2:
            audio = audio.unsqueeze(0).repeat(self.temporal_window, 1, 1)
            return audio

        raise ValueError(f"Unsupported audio shape: {tuple(audio.shape)}")

    def _read_label(self, path: Path) -> float:
        sample = self._load_file(path)
        label = _find_first(sample, LABEL_KEYS)
        label = torch.as_tensor(label).float().view(-1)[0]
        return float(label.item())

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self._load_file(self.samples[idx])

        face_crops = self._prepare_face(_find_first(sample, FACE_KEYS))
        audio_feat = self._prepare_audio(_find_first(sample, AUDIO_KEYS))
        label = torch.as_tensor(_find_first(sample, LABEL_KEYS), dtype=torch.float32).view(1)

        return {
            "face_crops": face_crops,
            "audio_feat": audio_feat,
            "label": label,
        }


def _build_sampler(dataset: AVAPreprocessedDataset) -> WeightedRandomSampler:
    labels = torch.tensor(dataset.labels, dtype=torch.long)
    class_counts = torch.bincount(labels, minlength=2).float().clamp(min=1)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels]

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


def _build_split_dataset(
    data_root: str,
    split_candidates: tuple[str, ...],
    temporal_window: int,
    max_samples: int | None,
) -> AVAPreprocessedDataset:
    for split in split_candidates:
        try:
            return AVAPreprocessedDataset(
                data_root=data_root,
                split=split,
                temporal_window=temporal_window,
                max_samples=max_samples,
            )
        except FileNotFoundError:
            continue
    raise FileNotFoundError(
        f"Could not find dataset splits {split_candidates} in {data_root}."
    )


def get_data_loaders(
    data_root: str,
    batch_size: int = 32,
    temporal_window: int = 5,
    num_workers: int = 4,
    balance_train: bool = True,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
):
    train_dataset = _build_split_dataset(
        data_root=data_root,
        split_candidates=("train",),
        temporal_window=temporal_window,
        max_samples=max_train_samples,
    )
    val_dataset = _build_split_dataset(
        data_root=data_root,
        split_candidates=("val", "valid", "validation"),
        temporal_window=temporal_window,
        max_samples=max_val_samples,
    )

    sampler = _build_sampler(train_dataset) if balance_train else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader
