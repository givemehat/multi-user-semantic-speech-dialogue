"""Knowledge-distillation-augmented speech context retrieval model (SCR).

Implements Section III-A-4 (Eqs. 6-9) and Section V-A (Eqs. 23-24) of
Liu & Ratnarajah (IEEE TNSE 2025).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import MemoryRetrievalConfig
from src.semantic.memory import MemoryEntry


@dataclass
class RetrievedContext:
    features: torch.Tensor  # concatenated selected historical unit IDs z_{s,u,t}
    scores: List[float]
    selected_meta: List[Tuple[int, str, int]]  # (time_slot, kind, topic_id)
    total_length: int


class BiSentenceEncoder(nn.Module):
    """InstanceNorm -> 2-layer CNN -> Transformer bi-sentence encoder -> [CLS] vector."""

    def __init__(self, vocab_size: int, cfg: MemoryRetrievalConfig):
        super().__init__()
        self.cfg = cfg
        dim = cfg.cls_dim
        self.embedding = nn.Embedding(vocab_size, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.inst_norm = nn.InstanceNorm1d(dim, affine=True)
        self.conv = nn.Sequential(
            nn.Conv1d(dim, cfg.cnn_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.cnn_channels, dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=cfg.encoder_heads,
            dim_feedforward=dim * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.encoder_layers)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, unit_ids: torch.Tensor) -> torch.Tensor:
        """Encode unit sequences (B, L) into dense [CLS] embeddings (B, cls_dim)."""
        if unit_ids.dim() == 1:
            unit_ids = unit_ids.unsqueeze(0)
        x = self.embedding(unit_ids.clamp(min=0, max=self.embedding.num_embeddings - 1))
        x_t = x.transpose(1, 2)  # (B, C, L)
        if x_t.shape[-1] > 1:
            x_t = self.inst_norm(x_t)
        x_t = self.conv(x_t)
        x = x_t.transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.transformer(x)
        return self.out_norm(x[:, 0, :])


class SpeechContextRetriever(nn.Module):
    """Retrieves top-G historical contexts fitting within ``L_max`` (Eqs. 6-9)."""

    def __init__(self, vocab_size: int, cfg: MemoryRetrievalConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = BiSentenceEncoder(vocab_size, cfg)

    def encode_sequence(self, unit_ids: torch.Tensor) -> torch.Tensor:
        return self.encoder(unit_ids)

    def retrieve(
        self,
        memory_entries: List[MemoryEntry],
        query_units: torch.Tensor,
        current_passage_len: int,
        max_input_length: Optional[int] = None,
    ) -> RetrievedContext:
        """Select top-g historical contexts maximizing dot-product similarity (Eqs. 7-9)."""
        l_max = self.cfg.max_input_length if max_input_length is None else max_input_length
        budget = max(0, l_max - current_passage_len - int(query_units.numel()))

        if not memory_entries or budget == 0:
            return RetrievedContext(
                features=torch.empty(0, dtype=torch.long, device=query_units.device),
                scores=[],
                selected_meta=[],
                total_length=0,
            )

        dev = next(self.parameters()).device
        q_vec = self.encode_sequence(query_units.to(dev)).squeeze(0)  # (D,)

        candidates: List[Tuple[float, torch.Tensor, Tuple[int, str, int]]] = []
        for entry in memory_entries:
            for kind, ctx_units in entry.contexts():
                if ctx_units.numel() == 0:
                    continue
                c_vec = self.encode_sequence(ctx_units.to(dev)).squeeze(0)
                score = float(torch.dot(q_vec, c_vec).item())
                candidates.append((score, ctx_units, (entry.time_slot, kind, entry.topic_id)))

        # Rank descending and keep top-G candidates
        candidates.sort(key=lambda item: item[0], reverse=True)
        top_candidates = candidates[: self.cfg.top_g]

        selected_feats: List[torch.Tensor] = []
        selected_scores: List[float] = []
        selected_meta: List[Tuple[int, str, int]] = []
        used = 0
        for score, ctx_units, meta in top_candidates:
            ctx_len = int(ctx_units.numel())
            if used + ctx_len <= budget:
                selected_feats.append(ctx_units.to(query_units.device))
                selected_scores.append(score)
                selected_meta.append(meta)
                used += ctx_len

        concat = (
            torch.cat(selected_feats, dim=0)
            if selected_feats
            else torch.empty(0, dtype=torch.long, device=query_units.device)
        )
        return RetrievedContext(
            features=concat,
            scores=selected_scores,
            selected_meta=selected_meta,
            total_length=used,
        )


class RawDotProductRetriever:
    """Ablation baseline (Proposed w/o SCR): direct dot-product on raw discrete features."""

    def __init__(self, cfg: MemoryRetrievalConfig):
        self.cfg = cfg

    def retrieve(
        self,
        memory_entries: List[MemoryEntry],
        query_units: torch.Tensor,
        current_passage_len: int,
        max_input_length: Optional[int] = None,
    ) -> RetrievedContext:
        l_max = self.cfg.max_input_length if max_input_length is None else max_input_length
        budget = max(0, l_max - current_passage_len - int(query_units.numel()))
        if not memory_entries or budget == 0:
            return RetrievedContext(
                features=torch.empty(0, dtype=torch.long, device=query_units.device),
                scores=[],
                selected_meta=[],
                total_length=0,
            )
        q = query_units.float().flatten()
        candidates: List[Tuple[float, torch.Tensor, Tuple[int, str, int]]] = []
        for entry in memory_entries:
            for kind, ctx_units in entry.contexts():
                if ctx_units.numel() == 0:
                    continue
                c = ctx_units.float().flatten()
                n = min(q.numel(), c.numel())
                score = float(torch.dot(q[:n], c[:n]).item()) / max(n, 1)
                candidates.append((score, ctx_units, (entry.time_slot, kind, entry.topic_id)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected_feats: List[torch.Tensor] = []
        selected_scores: List[float] = []
        selected_meta: List[Tuple[int, str, int]] = []
        used = 0
        for score, ctx_units, meta in candidates[: self.cfg.top_g]:
            if used + ctx_units.numel() <= budget:
                selected_feats.append(ctx_units.to(query_units.device))
                selected_scores.append(score)
                selected_meta.append(meta)
                used += int(ctx_units.numel())
        concat = (
            torch.cat(selected_feats, dim=0)
            if selected_feats
            else torch.empty(0, dtype=torch.long, device=query_units.device)
        )
        return RetrievedContext(concat, selected_scores, selected_meta, used)


def nll_contrastive_loss(
    queries: torch.Tensor,
    pos_contexts: torch.Tensor,
    neg_contexts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Negative log-likelihood retrieval loss (Eq. 24).

    When ``neg_contexts`` is None, uses in-batch negatives (standard DPR training).
    """
    if neg_contexts is None:
        logits = queries @ pos_contexts.T  # (B, B)
        labels = torch.arange(queries.shape[0], device=queries.device)
        return F.cross_entropy(logits, labels)

    # queries: (B, D), pos_contexts: (B, D), neg_contexts: (B, N_nc, D)
    pos_logit = (queries * pos_contexts).sum(dim=-1, keepdim=True)  # (B, 1)
    neg_logits = torch.bmm(neg_contexts, queries.unsqueeze(-1)).squeeze(-1)  # (B, N_nc)
    logits = torch.cat([pos_logit, neg_logits], dim=-1)
    labels = torch.zeros(queries.shape[0], dtype=torch.long, device=queries.device)
    return F.cross_entropy(logits, labels)


class DistillationRetrievalLoss(nn.Module):
    """Weighted sum of three NLL losses for teacher-student KD (Eq. 23).

    L_r = NLL(Q_S, C_S) + xi_1 * NLL(Q_S, C_T) + xi_2 * NLL(Q_T, C_S)
    """

    def __init__(self, xi_1: float = 0.5, xi_2: float = 0.5):
        super().__init__()
        self.xi_1 = xi_1
        self.xi_2 = xi_2

    def forward(
        self,
        q_student: torch.Tensor,
        c_student_pos: torch.Tensor,
        q_teacher: Optional[torch.Tensor] = None,
        c_teacher_pos: Optional[torch.Tensor] = None,
        c_student_neg: Optional[torch.Tensor] = None,
        c_teacher_neg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss_ss = nll_contrastive_loss(q_student, c_student_pos, c_student_neg)
        if q_teacher is None or c_teacher_pos is None:
            return loss_ss
        loss_st = nll_contrastive_loss(q_student, c_teacher_pos, c_teacher_neg)
        loss_ts = nll_contrastive_loss(q_teacher, c_student_pos, c_student_neg)
        return loss_ss + self.xi_1 * loss_st + self.xi_2 * loss_ts
