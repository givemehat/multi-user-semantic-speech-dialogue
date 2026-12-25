"""Generative speech QA answer model (Unit-LongT5-TQA + runnable Transformer proxy).

Implements Section III-E (Eq. 17) of Liu & Ratnarajah (IEEE TNSE 2025).
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn

from src.config import SemanticConfig


class UnitQAGenerator(nn.Module):
    """Seq2seq Transformer operating on recovered continuous semantic embeddings (Eq. 17)."""

    def __init__(
        self,
        embed_dim: int,
        dl_feature_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        vocab_size: int = 100,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.dl_feature_dim = dl_feature_dim
        self.vocab_size = vocab_size

        self.in_proj = nn.Linear(embed_dim, dl_feature_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dl_feature_dim,
            nhead=num_heads,
            dim_feedforward=dl_feature_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.query_tokens = nn.Parameter(torch.randn(1, 16, dl_feature_dim) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=dl_feature_dim,
            nhead=num_heads,
            dim_feedforward=dl_feature_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.unit_head = nn.Linear(dl_feature_dim, vocab_size)

    def forward(
        self,
        recovered_embeddings: torch.Tensor,
        answer_len: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate continuous answer features f_hat (B, T_a, D_dl) and unit logits (B, T_a, K)."""
        bsz = recovered_embeddings.shape[0]
        h = self.in_proj(recovered_embeddings)
        memory = self.encoder(h)

        # Dynamically slice or tile learned query tokens to match requested answer length
        if answer_len <= self.query_tokens.shape[1]:
            tgt = self.query_tokens[:, :answer_len, :].expand(bsz, -1, -1)
        else:
            repeats = (answer_len + self.query_tokens.shape[1] - 1) // self.query_tokens.shape[1]
            tgt = self.query_tokens.repeat(1, repeats, 1)[:, :answer_len, :].expand(bsz, -1, -1)

        answer_feats = self.decoder(tgt, memory)
        logits = self.unit_head(answer_feats)
        return answer_feats, logits


class PretrainedLongT5QA(nn.Module):
    """Optional wrapper for HuggingFace LongT5-TQA generative QA model."""

    def __init__(self, sem_cfg: SemanticConfig):
        super().__init__()
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "transformers is required for PretrainedLongT5QA. "
                "Install with: pip install -r requirements-pretrained.txt"
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(sem_cfg.qa_model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(sem_cfg.qa_model_name)

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        num_beams: int = 4,
    ) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.no_grad():
            ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)
