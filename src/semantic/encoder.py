"""Speech quantization semantic encoders (HuBERT-base + Token Fusion + K-means codebook).

Implements Section III-A-1 and III-A-2 (Eq. 1) of Liu & Ratnarajah (IEEE TNSE 2025).
Includes:
- ``HuBERTSemanticEncoder``: self-contained 12-layer Transformer with integrated Token
  Fusion and periodic K-means codebook updates (runs locally with no downloads).
- ``PretrainedHuBERTEncoder``: HuggingFace ``facebook/hubert-base-ls960`` wrapper patched
  with ``TokenFusionModule`` hooks between MHSA and FFN.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn

from src.config import SemanticConfig, TokenFusionConfig
from src.semantic.token_fusion import (
    TokenFusedTransformerBlock,
    analyze_model_linearity,
    patch_hubert_with_token_fusion,
)


class QuantizerCodebook(nn.Module):
    """Discrete codebook with periodic K-means centroid refinement (Section III-A-1)."""

    def __init__(self, codebook_size: int, embed_dim: int):
        super().__init__()
        self.codebook_size = codebook_size
        self.embed_dim = embed_dim
        self.register_buffer("centroids", torch.randn(codebook_size, embed_dim) * 0.1)

    @torch.no_grad()
    def update_kmeans(self, features: torch.Tensor, num_iters: int = 5) -> None:
        """Refine centroids via lightweight PyTorch K-means."""
        flat = features.detach().reshape(-1, self.embed_dim)
        if flat.shape[0] < self.codebook_size:
            return
        centroids = self.centroids.clone().to(flat.device)
        for _ in range(num_iters):
            dists = torch.cdist(flat, centroids)  # (N, K)
            assign = dists.argmin(dim=-1)
            for k in range(self.codebook_size):
                mask = assign == k
                if mask.any():
                    centroids[k] = flat[mask].mean(dim=0)
        self.centroids.copy_(centroids.to(self.centroids.device))

    def quantize(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map continuous features (B, L, C) -> discrete unit IDs (B, L) and quantized vectors."""
        orig_shape = features.shape[:-1]
        flat = features.reshape(-1, self.embed_dim)
        dists = torch.cdist(flat, self.centroids)
        unit_ids = dists.argmin(dim=-1).view(orig_shape)
        quantized = self.centroids[unit_ids]
        # Straight-through estimator preserves gradients for end-to-end training
        quantized_st = features + (quantized - features).detach()
        return unit_ids, quantized_st


class HuBERTSemanticEncoder(nn.Module):
    """Self-contained HuBERT-style 12-layer encoder with hybrid Token Fusion."""

    def __init__(
        self,
        sem_cfg: SemanticConfig,
        fusion_cfg: TokenFusionConfig,
        input_dim: int = 80,  # log-Mel / spectral feature dim
    ):
        super().__init__()
        self.sem_cfg = sem_cfg
        self.fusion_cfg = fusion_cfg
        self.dim = sem_cfg.hubert_dim

        # Front-end convolutional feature extractor (mirrors HuBERT waveform CNN)
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(input_dim, self.dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(self.dim, self.dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.max_len = 4096
        self.pos_emb = nn.Embedding(self.max_len, self.dim)
        self.blocks = nn.ModuleList(
            [
                TokenFusedTransformerBlock(
                    layer_idx=i,
                    embed_dim=self.dim,
                    num_heads=fusion_cfg.num_heads,
                    dropout=sem_cfg.dropout,
                    fusion_cfg=fusion_cfg,
                )
                for i in range(fusion_cfg.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.dim)
        self.codebook = QuantizerCodebook(sem_cfg.codebook_size, self.dim)

    def encode_features(
        self,
        spectrum: torch.Tensor,
        apply_fusion: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode spectral input (B, L, F) -> (unit_ids, continuous_features, quantized_features)."""
        bsz, seq_len, _ = spectrum.shape
        x = self.feature_extractor(spectrum.transpose(1, 2)).transpose(1, 2)
        pos_ids = torch.arange(seq_len, device=spectrum.device).clamp(max=self.max_len - 1)
        pos_enc = self.pos_emb(pos_ids).unsqueeze(0).expand(bsz, -1, -1)
        x = x + pos_enc

        for block in self.blocks:
            x, pos_enc = block(x, pos_enc, apply_fusion=apply_fusion)

        x = self.final_norm(x)
        unit_ids, quantized = self.codebook.quantize(x)
        return unit_ids, x, quantized

    def forward(
        self,
        passage_spec: torch.Tensor,
        question_spec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract {z_p, z_q} discrete units (Eq. 1); Token Fusion targets passage only."""
        zp_ids, _, _ = self.encode_features(
            passage_spec, apply_fusion=self.fusion_cfg.enabled
        )
        zq_ids, _, _ = self.encode_features(
            question_spec,
            apply_fusion=(
                self.fusion_cfg.enabled and not self.fusion_cfg.apply_to_passage_only
            ),
        )
        return zp_ids, zq_ids

    def calibrate_transition_depth(self) -> Tuple[list[float], int]:
        """Run functional linearity analysis (Eqs. 3-4) and update transition depth ``d``."""
        dev = next(self.parameters()).device
        scores, depth = analyze_model_linearity(
            blocks=list(self.blocks),
            embed_dim=self.dim,
            num_pairs=self.fusion_cfg.num_pairs,
            num_interp_steps=self.fusion_cfg.num_interp_steps,
            threshold=self.fusion_cfg.linearity_threshold,
            device=dev,
        )
        self.fusion_cfg.transition_depth = depth
        return scores, depth


class PretrainedHuBERTEncoder(nn.Module):
    """Optional wrapper around HuggingFace ``facebook/hubert-base-ls960`` with Token Fusion.

    Requires ``pip install -r requirements-pretrained.txt`` and downloads weights on first use.
    """

    def __init__(
        self,
        sem_cfg: SemanticConfig,
        fusion_cfg: TokenFusionConfig,
        kmeans_path: Optional[str] = None,
    ):
        super().__init__()
        try:
            from transformers import HubertModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "transformers is required for PretrainedHuBERTEncoder. "
                "Install with: pip install -r requirements-pretrained.txt"
            ) from exc

        self.sem_cfg = sem_cfg
        self.fusion_cfg = fusion_cfg
        self.hubert = HubertModel.from_pretrained(sem_cfg.hubert_model_name)
        if fusion_cfg.enabled:
            patch_hubert_with_token_fusion(self.hubert, fusion_cfg)
        self.codebook = QuantizerCodebook(sem_cfg.codebook_size, self.hubert.config.hidden_size)
        if kmeans_path is not None:
            import joblib  # type: ignore[import-not-found]

            km = joblib.load(kmeans_path)
            self.codebook.centroids.copy_(torch.tensor(km.cluster_centers_, dtype=torch.float32))

    def forward(self, waveform: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode 16 kHz raw waveform (B, T) into discrete units and hidden states."""
        outputs = self.hubert(waveform)
        hidden = outputs.last_hidden_state
        unit_ids, _ = self.codebook.quantize(hidden)
        return unit_ids, hidden
