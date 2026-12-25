"""Answer speech decoder / vocoder (HiFi-GAN proxy with Eq. 25 MSE loss).

Implements Section IV-B (Eq. 22) and Section V-A (Eq. 25) of Liu & Ratnarajah (2025).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class UnitVocoder(nn.Module):
    """Lightweight HiFi-GAN-style transposed-conv decoder mapping answer features to waveforms."""

    def __init__(
        self,
        feature_dim: int,
        waveform_samples_per_token: int = 16,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.samples_per_token = waveform_samples_per_token
        self.net = nn.Sequential(
            nn.Conv1d(feature_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(
                hidden_dim,
                hidden_dim // 2,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose1d(
                hidden_dim // 2,
                1,
                kernel_size=waveform_samples_per_token,
                stride=waveform_samples_per_token // 2,
                padding=waveform_samples_per_token // 4,
            ),
            nn.Tanh(),
        )

    def forward(self, answer_features: torch.Tensor) -> torch.Tensor:
        """Map recovered answer features (B, T_a, D) -> waveform proxy (B, T_a * samples_per_token)."""
        x = answer_features.transpose(1, 2)  # (B, D, T_a)
        wav = self.net(x).squeeze(1)
        return wav
