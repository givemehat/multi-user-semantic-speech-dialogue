"""Uplink and downlink JSC codecs (LSTM, Transformer, and MLP).

Implements Sections III-B, III-D, IV-A, IV-B, and VI-A-2/4 (Eqs. 10, 16, 18, 21, 26-27)
of Liu & Ratnarajah (IEEE TNSE 2025).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn as nn

from src.config import JSCConfig


def real_to_complex_symbols(real_tensor: torch.Tensor) -> torch.Tensor:
    """Pack real tensor (..., 2*M) into complex tensor (..., M)."""
    if real_tensor.shape[-1] % 2 != 0:
        pad = torch.zeros(*real_tensor.shape[:-1], 1, device=real_tensor.device, dtype=real_tensor.dtype)
        real_tensor = torch.cat([real_tensor, pad], dim=-1)
    half = real_tensor.shape[-1] // 2
    return torch.complex(real_tensor[..., :half], real_tensor[..., half:])


def complex_to_real_features(complex_tensor: torch.Tensor) -> torch.Tensor:
    """Unpack complex tensor (..., M) back into real tensor (..., 2*M)."""
    return torch.cat([complex_tensor.real, complex_tensor.imag], dim=-1)


class LSTMJSCEncoder(nn.Module):
    """Two-layer BiLSTM JSC encoder with dropout and linear latent projection."""

    def __init__(
        self,
        input_dim: int,
        hidden_1: int,
        hidden_2: int,
        latent_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=hidden_1 * 2,
            hidden_size=hidden_2,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_2 * 2, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, L, D_in) -> complex symbols (B, L * latent_dim // 2)."""
        h, _ = self.lstm1(x)
        h = self.drop1(h)
        h, _ = self.lstm2(h)
        h = self.drop2(h)
        latent = self.proj(h)  # (B, L, latent_dim)
        complex_seq = real_to_complex_symbols(latent)  # (B, L, latent_dim // 2)
        return complex_seq.reshape(x.shape[0], -1)


class LSTMJSCDecoder(nn.Module):
    """Two-layer BiLSTM JSC decoder restoring continuous features."""

    def __init__(
        self,
        latent_dim: int,
        hidden_1: int,
        hidden_2: int,
        output_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sym_per_step = max(1, latent_dim // 2)
        self.lstm1 = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=hidden_1 * 2,
            hidden_size=hidden_2,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_2 * 2, output_dim)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Decode complex symbols (B, L * latent_dim // 2) -> (B, L, D_out)."""
        bsz = rx_symbols.shape[0]
        reshaped = rx_symbols.view(bsz, seq_len, self.sym_per_step)
        real_feat = complex_to_real_features(reshaped)  # (B, L, latent_dim)
        h, _ = self.lstm1(real_feat)
        h = self.drop1(h)
        h, _ = self.lstm2(h)
        h = self.drop2(h)
        return self.proj(h)


class GRUJSCEncoder(nn.Module):
    """Two-layer bidirectional GRU JSC encoder (lightweight alternative to BiLSTM)."""

    def __init__(
        self,
        input_dim: int,
        hidden_1: int,
        hidden_2: int,
        latent_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gru1 = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(
            input_size=hidden_1 * 2,
            hidden_size=hidden_2,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_2 * 2, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, L, D_in) -> complex symbols (B, L * latent_dim // 2)."""
        h, _ = self.gru1(x)
        h = self.drop1(h)
        h, _ = self.gru2(h)
        h = self.drop2(h)
        latent = self.proj(h)
        return real_to_complex_symbols(latent).reshape(x.shape[0], -1)


class GRUJSCDecoder(nn.Module):
    """Two-layer bidirectional GRU JSC decoder restoring continuous features."""

    def __init__(
        self,
        latent_dim: int,
        hidden_1: int,
        hidden_2: int,
        output_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sym_per_step = max(1, latent_dim // 2)
        self.gru1 = nn.GRU(
            input_size=latent_dim,
            hidden_size=hidden_1,
            batch_first=True,
            bidirectional=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.gru2 = nn.GRU(
            input_size=hidden_1 * 2,
            hidden_size=hidden_2,
            batch_first=True,
            bidirectional=True,
        )
        self.drop2 = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden_2 * 2, output_dim)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        bsz = rx_symbols.shape[0]
        real_feat = complex_to_real_features(rx_symbols.view(bsz, seq_len, self.sym_per_step))
        h, _ = self.gru1(real_feat)
        h = self.drop1(h)
        h, _ = self.gru2(h)
        h = self.drop2(h)
        return self.proj(h)


class TCNBlock(nn.Module):
    """Dilated residual Temporal Convolutional Network block (same-length padding).

    Uses symmetric dilated convolutions for full bidirectional speech context
    (matching the bidirectional modeling capability of BiLSTM/BiGRU) while
    executing completely in parallel across the sequence dimension.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        padding = ((kernel_size - 1) * dilation) // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.norm1 = nn.GroupNorm(1, out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.norm2 = nn.GroupNorm(1, out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop1(self.act1(self.norm1(self.conv1(x))))
        h = self.drop2(self.act2(self.norm2(self.conv2(h))))
        return h + self.downsample(x)


class TCNJSCEncoder(nn.Module):
    """Multi-scale dilated TCN JSC encoder (parallel temporal modeling)."""

    def __init__(
        self,
        input_dim: int,
        channels: Tuple[int, ...],
        latent_dim: int,
        kernel_size: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        blocks = []
        in_ch = input_dim
        for idx, out_ch in enumerate(channels):
            dilation = 2 ** idx
            blocks.append(TCNBlock(in_ch, out_ch, kernel_size, dilation, dropout))
            in_ch = out_ch
        self.net = nn.Sequential(*blocks)
        self.proj = nn.Linear(in_ch, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode (B, L, D_in) -> complex symbols (B, L * latent_dim // 2)."""
        h = self.net(x.transpose(1, 2)).transpose(1, 2)  # (B, L, C_last)
        latent = self.proj(h)
        return real_to_complex_symbols(latent).reshape(x.shape[0], -1)


class TCNJSCDecoder(nn.Module):
    """Multi-scale dilated TCN JSC decoder restoring continuous features."""

    def __init__(
        self,
        latent_dim: int,
        channels: Tuple[int, ...],
        output_dim: int,
        kernel_size: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sym_per_step = max(1, latent_dim // 2)
        rev_ch = list(reversed(channels))
        blocks = []
        in_ch = latent_dim
        for idx, out_ch in enumerate(rev_ch):
            dilation = 2 ** idx
            blocks.append(TCNBlock(in_ch, out_ch, kernel_size, dilation, dropout))
            in_ch = out_ch
        self.net = nn.Sequential(*blocks)
        self.proj = nn.Linear(in_ch, output_dim)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        bsz = rx_symbols.shape[0]
        real_feat = complex_to_real_features(rx_symbols.view(bsz, seq_len, self.sym_per_step))
        h = self.net(real_feat.transpose(1, 2)).transpose(1, 2)
        return self.proj(h)


class TCNAttnJSCEncoder(nn.Module):
    """Lightweight TCN + single-layer Self-Attention hybrid JSC encoder.

    Combines dilated convolutions (fast local acoustic/phoneme modeling) with one
    compact Transformer encoder layer (global utterance-level context for channel
    equalization and semantic preservation).
    """

    def __init__(
        self,
        input_dim: int,
        channels: Tuple[int, ...],
        latent_dim: int,
        kernel_size: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        blocks = []
        in_ch = input_dim
        for idx, out_ch in enumerate(channels):
            blocks.append(TCNBlock(in_ch, out_ch, kernel_size, dilation=2 ** idx, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*blocks)
        nhead = num_heads if in_ch % num_heads == 0 else 1
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=in_ch,
            nhead=nhead,
            dim_feedforward=in_ch * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.proj = nn.Linear(in_ch, latent_dim)
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        h = self.attn_layer(h)
        latent = self.proj(h)
        return real_to_complex_symbols(latent).reshape(x.shape[0], -1)


class TCNAttnJSCDecoder(nn.Module):
    """Lightweight TCN + single-layer Self-Attention hybrid JSC decoder."""

    def __init__(
        self,
        latent_dim: int,
        channels: Tuple[int, ...],
        output_dim: int,
        kernel_size: int = 3,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.sym_per_step = max(1, latent_dim // 2)
        rev_ch = list(reversed(channels))
        blocks = []
        in_ch = latent_dim
        for idx, out_ch in enumerate(rev_ch):
            blocks.append(TCNBlock(in_ch, out_ch, kernel_size, dilation=2 ** idx, dropout=dropout))
            in_ch = out_ch
        self.tcn = nn.Sequential(*blocks)
        nhead = num_heads if in_ch % num_heads == 0 else 1
        self.attn_layer = nn.TransformerEncoderLayer(
            d_model=in_ch,
            nhead=nhead,
            dim_feedforward=in_ch * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.proj = nn.Linear(in_ch, output_dim)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        bsz = rx_symbols.shape[0]
        real_feat = complex_to_real_features(rx_symbols.view(bsz, seq_len, self.sym_per_step))
        h = self.tcn(real_feat.transpose(1, 2)).transpose(1, 2)
        h = self.attn_layer(h)
        return self.proj(h)


class TransformerJSCEncoder(nn.Module):
    """Transformer-based JSC encoder baseline (Proposed w/ TR JSC)."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        nhead = num_heads if input_dim % num_heads == 0 else 1
        layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=nhead,
            dim_feedforward=input_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.proj = nn.Linear(input_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        latent = self.proj(h)
        return real_to_complex_symbols(latent).reshape(x.shape[0], -1)


class TransformerJSCDecoder(nn.Module):
    """Transformer-based JSC decoder baseline (Proposed w/ TR JSC)."""

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.sym_per_step = max(1, latent_dim // 2)
        self.in_proj = nn.Linear(latent_dim, output_dim)
        nhead = num_heads if output_dim % num_heads == 0 else 1
        layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=nhead,
            dim_feedforward=output_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.out_proj = nn.Linear(output_dim, output_dim)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        bsz = rx_symbols.shape[0]
        real_feat = complex_to_real_features(rx_symbols.view(bsz, seq_len, self.sym_per_step))
        h = self.decoder(self.in_proj(real_feat))
        return self.out_proj(h)


class MLPJSCEncoder(nn.Module):
    """MLP-based JSC encoder baseline (Proposed w/ MLP JSC)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...],
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        prev = input_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(prev, h))
            if i < len(hidden_dims) - 1:
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
            prev = h
        self.net = nn.Sequential(*layers)
        self.latent_dim = hidden_dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.net(x)
        return real_to_complex_symbols(latent).reshape(x.shape[0], -1)


class MLPJSCDecoder(nn.Module):
    """MLP-based JSC decoder baseline (Proposed w/ MLP JSC)."""

    def __init__(
        self,
        hidden_dims: Tuple[int, ...],
        output_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        rev = list(reversed(hidden_dims))
        self.latent_dim = rev[0]
        self.sym_per_step = max(1, self.latent_dim // 2)
        layers = []
        prev = rev[0]
        for h in rev[1:]:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, rx_symbols: torch.Tensor, seq_len: int) -> torch.Tensor:
        bsz = rx_symbols.shape[0]
        real_feat = complex_to_real_features(rx_symbols.view(bsz, seq_len, self.sym_per_step))
        return self.net(real_feat)


@dataclass
class JSCCodecPair:
    ul_encoder: nn.Module
    ul_decoder: nn.Module
    dl_encoder: nn.Module
    dl_decoder: nn.Module


def build_jsc_pair(cfg: JSCConfig, jsc_type: str | None = None) -> JSCCodecPair:
    """Factory creating matched UL and DL JSC encoder-decoder pairs."""
    kind = (cfg.jsc_type if jsc_type is None else jsc_type).lower()
    if kind == "lstm":
        return JSCCodecPair(
            ul_encoder=LSTMJSCEncoder(
                cfg.ul_embed_dim, cfg.ul_hidden_1, cfg.ul_hidden_2, cfg.ul_latent_dim, cfg.dropout
            ),
            ul_decoder=LSTMJSCDecoder(
                cfg.ul_latent_dim, cfg.ul_hidden_2, cfg.ul_hidden_1, cfg.ul_embed_dim, cfg.dropout
            ),
            dl_encoder=LSTMJSCEncoder(
                cfg.dl_embed_dim, cfg.dl_hidden_1, cfg.dl_hidden_2, cfg.dl_latent_dim, cfg.dropout
            ),
            dl_decoder=LSTMJSCDecoder(
                cfg.dl_latent_dim, cfg.dl_hidden_2, cfg.dl_hidden_1, cfg.dl_embed_dim, cfg.dropout
            ),
        )
    if kind == "gru":
        return JSCCodecPair(
            ul_encoder=GRUJSCEncoder(
                cfg.ul_embed_dim, cfg.ul_hidden_1, cfg.ul_hidden_2, cfg.ul_latent_dim, cfg.dropout
            ),
            ul_decoder=GRUJSCDecoder(
                cfg.ul_latent_dim, cfg.ul_hidden_2, cfg.ul_hidden_1, cfg.ul_embed_dim, cfg.dropout
            ),
            dl_encoder=GRUJSCEncoder(
                cfg.dl_embed_dim, cfg.dl_hidden_1, cfg.dl_hidden_2, cfg.dl_latent_dim, cfg.dropout
            ),
            dl_decoder=GRUJSCDecoder(
                cfg.dl_latent_dim, cfg.dl_hidden_2, cfg.dl_hidden_1, cfg.dl_embed_dim, cfg.dropout
            ),
        )
    if kind == "tcn":
        return JSCCodecPair(
            ul_encoder=TCNJSCEncoder(
                cfg.ul_embed_dim, cfg.tcn_channels_ul, cfg.ul_latent_dim, cfg.tcn_kernel_size, cfg.dropout
            ),
            ul_decoder=TCNJSCDecoder(
                cfg.ul_latent_dim, cfg.tcn_channels_ul, cfg.ul_embed_dim, cfg.tcn_kernel_size, cfg.dropout
            ),
            dl_encoder=TCNJSCEncoder(
                cfg.dl_embed_dim, cfg.tcn_channels_dl, cfg.dl_latent_dim, cfg.tcn_kernel_size, cfg.dropout
            ),
            dl_decoder=TCNJSCDecoder(
                cfg.dl_latent_dim, cfg.tcn_channels_dl, cfg.dl_embed_dim, cfg.tcn_kernel_size, cfg.dropout
            ),
        )
    if kind == "tcn_attn":
        return JSCCodecPair(
            ul_encoder=TCNAttnJSCEncoder(
                cfg.ul_embed_dim, cfg.tcn_channels_ul, cfg.ul_latent_dim, cfg.tcn_kernel_size, cfg.tr_heads, cfg.dropout
            ),
            ul_decoder=TCNAttnJSCDecoder(
                cfg.ul_latent_dim, cfg.tcn_channels_ul, cfg.ul_embed_dim, cfg.tcn_kernel_size, cfg.tr_heads, cfg.dropout
            ),
            dl_encoder=TCNAttnJSCEncoder(
                cfg.dl_embed_dim, cfg.tcn_channels_dl, cfg.dl_latent_dim, cfg.tcn_kernel_size, cfg.tr_heads, cfg.dropout
            ),
            dl_decoder=TCNAttnJSCDecoder(
                cfg.dl_latent_dim, cfg.tcn_channels_dl, cfg.dl_embed_dim, cfg.tcn_kernel_size, cfg.tr_heads, cfg.dropout
            ),
        )
    if kind == "transformer":
        return JSCCodecPair(
            ul_encoder=TransformerJSCEncoder(
                cfg.ul_embed_dim, cfg.ul_latent_dim, cfg.tr_layers, cfg.tr_heads, cfg.dropout
            ),
            ul_decoder=TransformerJSCDecoder(
                cfg.ul_latent_dim, cfg.ul_embed_dim, cfg.tr_layers, cfg.tr_heads, cfg.dropout
            ),
            dl_encoder=TransformerJSCEncoder(
                cfg.dl_embed_dim, cfg.dl_latent_dim, cfg.tr_layers, cfg.tr_heads, cfg.dropout
            ),
            dl_decoder=TransformerJSCDecoder(
                cfg.dl_latent_dim, cfg.dl_embed_dim, cfg.tr_layers, cfg.tr_heads, cfg.dropout
            ),
        )
    if kind == "mlp":
        return JSCCodecPair(
            ul_encoder=MLPJSCEncoder(cfg.ul_embed_dim, cfg.ul_mlp_hidden, cfg.dropout),
            ul_decoder=MLPJSCDecoder(cfg.ul_mlp_hidden, cfg.ul_embed_dim, cfg.dropout),
            dl_encoder=MLPJSCEncoder(cfg.dl_embed_dim, cfg.dl_mlp_hidden, cfg.dropout),
            dl_decoder=MLPJSCDecoder(cfg.dl_mlp_hidden, cfg.dl_embed_dim, cfg.dropout),
        )
    raise ValueError(f"Unsupported JSC codec type: {kind}")
