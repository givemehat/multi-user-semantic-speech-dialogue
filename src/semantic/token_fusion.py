"""Token fusion (BSM + hybrid pruning/MLERP) and functional linearity analysis.

Implements Section III-A-2 (Eqs. 2-4) of Liu & Ratnarajah (IEEE TNSE 2025).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import TokenFusionConfig


def _safe_num_reduce(seq_len: int, num_reduce: int) -> int:
    if seq_len <= 1 or num_reduce <= 0:
        return 0
    return min(num_reduce, seq_len - 1)


def bipartite_soft_matching_scores(
    tokens: torch.Tensor,
    window_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute BSM similarity between even (A) and odd (B) tokens within a temporal window.

    Args:
        tokens: (B, L, C)
        window_size: maximum index offset between matched tokens to preserve temporal locality.

    Returns:
        best_scores: (B, L_A) highest cosine similarity for each token in A.
        best_b_idx: (B, L_A) index in B corresponding to best_scores.
    """
    bsz, seq_len, _ = tokens.shape
    normed = F.normalize(tokens, p=2, dim=-1, eps=1e-8)
    a = normed[:, 0::2, :]  # (B, L_A, C)
    b = normed[:, 1::2, :]  # (B, L_B, C)
    l_a, l_b = a.shape[1], b.shape[1]
    if l_b == 0:
        return (
            torch.full((bsz, l_a), -1e9, device=tokens.device, dtype=tokens.dtype),
            torch.zeros((bsz, l_a), device=tokens.device, dtype=torch.long),
        )
    sim = torch.bmm(a, b.transpose(1, 2))  # (B, L_A, L_B)

    # Restrict matching to temporally proximate tokens |2i - (2j+1)| <= window_size
    pos_a = torch.arange(l_a, device=tokens.device) * 2
    pos_b = torch.arange(l_b, device=tokens.device) * 2 + 1
    dist = (pos_a.unsqueeze(1) - pos_b.unsqueeze(0)).abs()
    mask = dist > window_size
    sim = sim.masked_fill(mask.unsqueeze(0), -1e9)
    best_scores, best_b_idx = sim.max(dim=-1)
    return best_scores, best_b_idx


def prune_tokens(
    tokens: torch.Tensor,
    pos_enc: Optional[torch.Tensor],
    num_reduce: int,
    window_size: int = 8,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Prune ``num_reduce`` most redundant tokens using BSM similarity (early layers l < d)."""
    bsz, seq_len, dim = tokens.shape
    n_r = _safe_num_reduce(seq_len, num_reduce)
    if n_r == 0:
        return tokens, pos_enc

    best_scores, _ = bipartite_soft_matching_scores(tokens, window_size=window_size)
    # Mark tokens in set A with highest similarity to a neighbor in B as redundant.
    num_a = best_scores.shape[1]
    n_drop_from_a = min(n_r, num_a)
    drop_a_pos = torch.topk(best_scores, k=n_drop_from_a, dim=-1).indices * 2  # (B, k)

    keep_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=tokens.device)
    keep_mask.scatter_(1, drop_a_pos, False)

    # If n_r exceeded set A size, drop additional tail tokens
    extra = n_r - n_drop_from_a
    if extra > 0:
        remaining_needed = seq_len - n_r
        out_tokens = []
        out_pos = [] if pos_enc is not None else None
        for i in range(bsz):
            kept = tokens[i][keep_mask[i]][:remaining_needed]
            out_tokens.append(kept)
            if out_pos is not None and pos_enc is not None:
                out_pos.append(pos_enc[i][keep_mask[i]][:remaining_needed])
        return torch.stack(out_tokens, dim=0), (
            torch.stack(out_pos, dim=0) if out_pos is not None else None
        )

    keep_len = seq_len - n_drop_from_a
    # Preserve temporal ordering via sort of kept indices
    out_tokens = tokens[keep_mask].view(bsz, keep_len, dim)
    out_pos = pos_enc[keep_mask].view(bsz, keep_len, -1) if pos_enc is not None else None
    return out_tokens, out_pos


def mlerp_merge_tokens(
    tokens: torch.Tensor,
    pos_enc: Optional[torch.Tensor],
    num_reduce: int,
    window_size: int = 8,  # kept for unified signature
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Maximum Norm Linear Interpolation (MLERP) merging (deeper layers l >= d).

    Implements the exact formula in Section III-A-2:
    Given X = {x_1, ..., x_{N_M}}, partition into N_M - N_R groups where the first
    N_M - N_R - 1 groups contain floor(N_M / (N_M - N_R)) tokens and the last group
    contains the remainder. For group X_k:
        x_bar_k = mean(X_k)
        MLERP(X_k) = (x_bar_k / ||x_bar_k||_2) * max_n ||x_{k,n}||_2
    """
    del window_size  # grouping follows temporal order directly as specified in the paper
    bsz, seq_len, _ = tokens.shape
    n_r = _safe_num_reduce(seq_len, num_reduce)
    if n_r == 0:
        return tokens, pos_enc

    n_groups = seq_len - n_r
    base_size = max(1, seq_len // n_groups)

    merged_list: List[torch.Tensor] = []
    pos_list: List[torch.Tensor] = []

    cursor = 0
    for k in range(n_groups):
        if k < n_groups - 1:
            end = min(cursor + base_size, seq_len - (n_groups - 1 - k))
        else:
            end = seq_len
        group = tokens[:, cursor:end, :]  # (B, N_k, C)
        x_bar = group.mean(dim=1)  # (B, C)
        x_bar_norm = torch.linalg.norm(x_bar, dim=-1, keepdim=True).clamp(min=1e-8)
        max_norm = torch.linalg.norm(group, dim=-1).max(dim=1, keepdim=True).values
        merged_k = (x_bar / x_bar_norm) * max_norm
        merged_list.append(merged_k)

        if pos_enc is not None:
            pos_list.append(pos_enc[:, cursor:end, :].mean(dim=1))
        cursor = end

    merged_tokens = torch.stack(merged_list, dim=1)  # (B, n_groups, C)
    merged_pos = torch.stack(pos_list, dim=1) if pos_enc is not None else None
    return merged_tokens, merged_pos


class TokenFusionModule(nn.Module):
    """Hybrid reduction operator applied between MHSA and FFN in layer ``layer_idx`` (Eq. 2)."""

    def __init__(self, layer_idx: int, cfg: TokenFusionConfig):
        super().__init__()
        self.layer_idx = layer_idx
        self.cfg = cfg

    @property
    def method(self) -> str:
        return "prune" if self.layer_idx < self.cfg.transition_depth else "mlerp"

    def forward(
        self,
        tokens: torch.Tensor,
        pos_enc: Optional[torch.Tensor] = None,
        num_reduce: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.cfg.enabled:
            return tokens, pos_enc
        n_r = self.cfg.num_reduce if num_reduce is None else num_reduce
        if self.method == "prune":
            return prune_tokens(tokens, pos_enc, n_r, window_size=self.cfg.window_size)
        return mlerp_merge_tokens(tokens, pos_enc, n_r, window_size=self.cfg.window_size)


class TokenFusedTransformerBlock(nn.Module):
    """Transformer block placing Token Fusion after MHSA and before FFN."""

    def __init__(
        self,
        layer_idx: int,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        fusion_cfg: Optional[TokenFusionConfig] = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion = TokenFusionModule(layer_idx, fusion_cfg) if fusion_cfg else None
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos_enc: Optional[torch.Tensor] = None,
        apply_fusion: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        if apply_fusion and self.fusion is not None:
            x, pos_enc = self.fusion(x, pos_enc)
        x = x + self.ffn(self.norm2(x))
        return x, pos_enc


def compute_functional_linearity(
    layer_fn: Callable[[torch.Tensor], torch.Tensor],
    token_pairs: List[Tuple[torch.Tensor, torch.Tensor]],
    num_interp_steps: int = 10,
) -> float:
    """Compute average functional linearity FL_avg(f_l) across token pairs (Eqs. 3-4).

    A value close to 1.0 indicates nearly linear layer behavior (ideal for MLERP).
    A lower value indicates strong nonlinearity (better suited for pruning).
    """
    if num_interp_steps < 2:
        raise ValueError("num_interp_steps must be >= 2")
    deltas = torch.linspace(0.0, 1.0, steps=num_interp_steps)
    scores: List[float] = []
    with torch.no_grad():
        for v1, v2 in token_pairs:
            # Ensure shape (1, 1, C) for transformer block compatibility
            x1 = v1.view(1, 1, -1)
            x2 = v2.view(1, 1, -1)
            num = torch.linalg.norm(layer_fn(x1) - layer_fn(x2)).item()
            denom = 0.0
            prev_out = layer_fn(x1)
            for d_val in deltas[1:]:
                vt = (1.0 - float(d_val)) * x1 + float(d_val) * x2
                cur_out = layer_fn(vt)
                denom += torch.linalg.norm(cur_out - prev_out).item()
                prev_out = cur_out
            scores.append(num / max(denom, 1e-12))
    return float(sum(scores) / max(1, len(scores)))


def select_transition_depth(
    fl_scores: List[float],
    threshold: float = 0.7,
) -> int:
    """Select smallest layer index d where FL_avg(f_l) >= tau_d (Section III-A-2)."""
    for idx, score in enumerate(fl_scores):
        if score >= threshold:
            return idx
    return len(fl_scores)


def analyze_model_linearity(
    blocks: List[nn.Module],
    embed_dim: int,
    num_pairs: int = 100,
    num_interp_steps: int = 10,
    threshold: float = 0.7,
    device: Optional[torch.device] = None,
) -> Tuple[List[float], int]:
    """Run functional linearity analysis over all transformer blocks (Fig. 2b)."""
    dev = device or torch.device("cpu")
    pairs = [
        (torch.randn(embed_dim, device=dev), torch.randn(embed_dim, device=dev))
        for _ in range(num_pairs)
    ]
    scores: List[float] = []
    for blk in blocks:
        blk.eval()

        def _fn(t: torch.Tensor, _b: nn.Module = blk) -> torch.Tensor:
            out = _b(t, apply_fusion=False) if isinstance(_b, TokenFusedTransformerBlock) else _b(t)
            return out[0] if isinstance(out, tuple) else out

        scores.append(compute_functional_linearity(_fn, pairs, num_interp_steps))
    depth = select_transition_depth(scores, threshold=threshold)
    return scores, depth


def patch_hubert_with_token_fusion(
    hubert_model: nn.Module,
    cfg: TokenFusionConfig,
) -> nn.Module:
    """Attach TokenFusionModule hooks between MHSA and FFN in a HuggingFace HuBERT encoder.

    Works on ``transformers.HubertModel`` where each encoder layer contains
    ``attention`` and ``feed_forward`` submodules.
    """
    layers = getattr(getattr(hubert_model, "encoder", None), "layers", None)
    if layers is None:
        raise ValueError("Expected a HuBERT model with `.encoder.layers`.")
    for idx, layer in enumerate(layers):
        fusion = TokenFusionModule(idx, cfg)
        layer._token_fusion = fusion  # type: ignore[attr-defined]
        orig_forward = layer.forward

        def _make_wrapped(orig_fn: Callable, fus: TokenFusionModule):
            def wrapped(hidden_states: torch.Tensor, *args, **kwargs):
                out = orig_fn(hidden_states, *args, **kwargs)
                if isinstance(out, tuple):
                    hs, rest = out[0], out[1:]
                    hs, _ = fus(hs, None)
                    return (hs, *rest)
                hs, _ = fus(out, None)
                return hs

            return wrapped

        layer.forward = _make_wrapped(orig_forward, fusion)
    return hubert_model
