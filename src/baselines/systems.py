"""Benchmark & ablation configurations matching Section VI-A-4 of IEEE TNSE 2025.

Defines:
- Proposed (LSTM JSC + SCR + TF + REDQ + ET)
- Proposed w/ TR JSC
- Proposed w/ MLP JSC
- Proposed w/o SCR
- Proposed w/o SCR+TF
- Proposed w/o SCR+TF+REDQ
- Proposed w/o SCR+TF+ET
- DeepSC-ST-SQA (architectural proxy: CNN/RNN + MLP JSC + no TF/SCR)
- DeepSC-SQA (architectural proxy: ASR/text + MLP JSC + no TF/SCR)
- SAC-ST-SQA (architectural proxy: SVD precoding + MLP JSC + no TF/SCR)
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict

from src.config import SystemConfig


BENCHMARK_VARIANTS: Dict[str, str] = {
    "Proposed": "LSTM JSC + Token Fusion + KD-SCR + REDQ + End-to-End Training",
    "Proposed w/ GRU JSC": "GRU JSC + Token Fusion + KD-SCR + REDQ + ET (lightweight RNN)",
    "Proposed w/ TCN JSC": "TCN JSC + Token Fusion + KD-SCR + REDQ + ET (dilated parallel conv)",
    "Proposed w/ TCN-Attn JSC": "TCN-Attention Hybrid JSC + TF + KD-SCR + REDQ + ET",
    "Proposed w/ TR JSC": "Transformer JSC + Token Fusion + KD-SCR + REDQ + ET",
    "Proposed w/ MLP JSC": "MLP JSC + Token Fusion + KD-SCR + REDQ + ET",
    "Proposed w/o SCR": "LSTM JSC + Token Fusion + Raw Dot Retrieval + REDQ + ET",
    "Proposed w/o SCR+TF": "LSTM JSC + No TF + Raw Dot Retrieval + REDQ + ET",
    "Proposed w/o SCR+TF+REDQ": "LSTM JSC + No TF + Raw Dot + Equal Resource + ET",
    "Proposed w/o SCR+TF+ET": "LSTM JSC + No TF + Raw Dot + REDQ + Separate Training",
    "DeepSC-ST-SQA": "CNN/RNN + MLP JSC + No TF/SCR + Separate Training",
    "DeepSC-SQA": "ASR/Text + MLP JSC + No TF/SCR + Separate Training",
    "SAC-ST-SQA": "SVD Precoding + MLP JSC + No TF/SCR + Separate Training",
}


def make_variant_config(base_cfg: SystemConfig, variant: str) -> SystemConfig:
    """Clone ``base_cfg`` and apply ablation flags for ``variant``."""
    cfg = deepcopy(base_cfg)
    if variant == "Proposed":
        return cfg
    if variant == "Proposed w/ GRU JSC":
        cfg.jsc.jsc_type = "gru"
        return cfg
    if variant == "Proposed w/ TCN JSC":
        cfg.jsc.jsc_type = "tcn"
        return cfg
    if variant == "Proposed w/ TCN-Attn JSC":
        cfg.jsc.jsc_type = "tcn_attn"
        return cfg
    if variant == "Proposed w/ TR JSC":
        cfg.jsc.jsc_type = "transformer"
        return cfg
    if variant == "Proposed w/ MLP JSC":
        cfg.jsc.jsc_type = "mlp"
        return cfg
    if variant == "Proposed w/o SCR":
        cfg.retrieval.enabled = False
        return cfg
    if variant == "Proposed w/o SCR+TF":
        cfg.retrieval.enabled = False
        cfg.token_fusion.enabled = False
        return cfg
    if variant == "Proposed w/o SCR+TF+REDQ":
        cfg.retrieval.enabled = False
        cfg.token_fusion.enabled = False
        cfg.redq.enabled = False
        return cfg
    if variant == "Proposed w/o SCR+TF+ET":
        cfg.retrieval.enabled = False
        cfg.token_fusion.enabled = False
        cfg.training.end_to_end_enabled = False
        return cfg
    if variant in ("DeepSC-ST-SQA", "DeepSC-SQA", "SAC-ST-SQA"):
        cfg.jsc.jsc_type = "mlp"
        cfg.retrieval.enabled = False
        cfg.token_fusion.enabled = False
        cfg.redq.enabled = False
        cfg.training.end_to_end_enabled = False
        return cfg
    raise ValueError(f"Unknown variant '{variant}'. Valid: {list(BENCHMARK_VARIANTS)}")
