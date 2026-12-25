"""Evaluation metrics matching Section VI of Liu & Ratnarajah (IEEE TNSE 2025).

Includes:
- Exact LCS-based ROUGE-L F1 score (Lin, 2004 [52])
- Token-sequence semantic accuracy proxy for unit-level simulation evaluation
- Parameter count, FLOPs estimator, and symbol compression ratio vs. traditional
  AMR-WB + Polar + 64-QAM / LDPC baseline (Table II).
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import torch
import torch.nn as nn


def _lcs_length(seq_a: Sequence, seq_b: Sequence) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0 or n == 0:
        return 0
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            if ai == seq_b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]


def rouge_l_score(
    prediction: Sequence,
    reference: Sequence,
    beta: float = 1.0,
) -> Dict[str, float]:
    """Compute exact ROUGE-L precision, recall, and F-measure."""
    if isinstance(prediction, str):
        pred_tokens: Sequence = prediction.lower().strip().split()
    else:
        pred_tokens = list(prediction)
    if isinstance(reference, str):
        ref_tokens: Sequence = reference.lower().strip().split()
    else:
        ref_tokens = list(reference)

    if len(pred_tokens) == 0 or len(ref_tokens) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    lcs = _lcs_length(pred_tokens, ref_tokens)
    precision = lcs / len(pred_tokens)
    recall = lcs / len(ref_tokens)
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        beta_sq = beta ** 2
        f1 = (1 + beta_sq) * precision * recall / (recall + beta_sq * precision)
    return {"precision": precision, "recall": recall, "f1": f1}


def batch_rouge_l(predictions: List[Sequence], references: List[Sequence]) -> float:
    """Average ROUGE-L F1 across a batch of sequences."""
    if not predictions:
        return 0.0
    return float(
        sum(rouge_l_score(p, r)["f1"] for p, r in zip(predictions, references))
        / len(predictions)
    )


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def estimate_linear_lstm_flops(
    module: nn.Module,
    seq_len: int = 100,
    batch_size: int = 1,
) -> int:
    """Analytical FLOPs estimate for Linear, Conv1d, and LSTM/BiLSTM layers."""
    total_flops = 0
    for m in module.modules():
        if isinstance(m, nn.Linear):
            total_flops += 2 * batch_size * seq_len * m.in_features * m.out_features
        elif isinstance(m, nn.Conv1d):
            out_len = max(1, seq_len // max(1, m.stride[0]))
            total_flops += (
                2
                * batch_size
                * out_len
                * m.out_channels
                * (m.in_channels // m.groups)
                * m.kernel_size[0]
            )
        elif isinstance(m, nn.LSTM):
            dirs = 2 if m.bidirectional else 1
            for layer_idx in range(m.num_layers):
                in_dim = m.input_size if layer_idx == 0 else m.hidden_size * dirs
                h = m.hidden_size
                # 4 gates * (W_ih + W_hh) MACs * 2 FLOPs/MAC
                flops_per_step = 2 * 4 * (in_dim * h + h * h)
                total_flops += batch_size * seq_len * dirs * flops_per_step
        elif isinstance(m, nn.GRU):
            dirs = 2 if m.bidirectional else 1
            for layer_idx in range(m.num_layers):
                in_dim = m.input_size if layer_idx == 0 else m.hidden_size * dirs
                h = m.hidden_size
                # 3 gates * (W_ih + W_hh) MACs * 2 FLOPs/MAC
                flops_per_step = 2 * 3 * (in_dim * h + h * h)
                total_flops += batch_size * seq_len * dirs * flops_per_step
        elif isinstance(m, nn.MultiheadAttention):
            d = m.embed_dim
            # QKV projections + attention scores + context + output proj
            total_flops += batch_size * (
                8 * seq_len * d * d + 4 * seq_len * seq_len * d
            )
    return int(total_flops)


def symbol_compression_ratio(
    semantic_symbols: float,
    traditional_symbols: float,
) -> float:
    """Fraction of symbols saved relative to the traditional AMR-WB/Polar/LDPC baseline."""
    if traditional_symbols <= 0:
        return 0.0
    return float(1.0 - semantic_symbols / traditional_symbols)


def effective_speech_duration_s(
    max_tokens: int = 4096,
    frame_rate_hz: int = 50,
    num_layers: int = 12,
    num_reduce_per_layer: int = 60,
    avg_chunk_tokens: int = 1900,
) -> float:
    """Estimate effective speech duration (seconds) fitting in ``L_max``.

    Without token fusion: ~4096 / 50 = 81.9 s (~79.7 s reported in Table II after framing).
    With token fusion (12 * N_R reduced per passage chunk): extends capacity
    significantly (127.8 s reported in Table II for N_R = 60).
    """
    if num_reduce_per_layer <= 0:
        return float(max_tokens / frame_rate_hz)
    reduced_per_chunk = min(avg_chunk_tokens - 1, num_layers * num_reduce_per_layer)
    kept_ratio = max(0.1, (avg_chunk_tokens - reduced_per_chunk) / avg_chunk_tokens)
    return float((max_tokens / kept_ratio) / frame_rate_hz)
