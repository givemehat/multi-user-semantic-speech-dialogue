"""Massive MIMO channel model with imperfect CSI, L-MMSE UL, and RZF DL.

Implements Sections III-C and IV-A (Eqs. 11-15, 19-20) of Liu & Ratnarajah (2025):
- AWGN, Rayleigh, and Rician fading channels
- Imperfect CSI: h_hat = h + delta_h, delta_h ~ CN(0, sigma_e^2 I_W)
- Uplink L-MMSE receive beamformer (Eq. 12) and rate / delay (Eq. 15)
- Downlink RZF precoder (Eq. 20) and rate / delay (Eq. 19)
- SVD precoder helper for the SAC-ST-SQA benchmark
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import math
import torch

from src.config import ChannelConfig


def dbm_to_watt(dbm: float) -> float:
    return 10.0 ** ((dbm - 30.0) / 10.0)


def _complex_normal(
    shape: Tuple[int, ...],
    std: float = 1.0,
    dtype: torch.dtype = torch.complex64,
) -> torch.Tensor:
    """Zero-mean circularly symmetric complex Gaussian CN(0, std^2)."""
    scale = std / math.sqrt(2.0)
    real = torch.randn(shape) * scale
    imag = torch.randn(shape) * scale
    return torch.complex(real, imag).to(dtype)


def lmmse_receive_vectors(
    h_hat: torch.Tensor,
    user_power_w: float,
    noise_var: float,
) -> torch.Tensor:
    """Compute per-user uplink L-MMSE receive vectors (Eq. 12).

    Args:
        h_hat: Estimated uplink channel matrix of shape (W, U), complex.
        user_power_w: Transmit power P_S per user.
        noise_var: Noise variance sigma_n^2.

    Returns:
        Beamforming matrix W_UL of shape (W, U), column u is w_{u,t}^{UL}.
    """
    h_cpu = h_hat.detach().to(device="cpu", dtype=torch.complex128)
    num_antennas, num_users = h_cpu.shape
    eye = torch.eye(num_antennas, dtype=torch.complex128)
    # Full covariance sum_j P_S h_j h_j^H + sigma_n^2 I
    total_cov = user_power_w * (h_cpu @ h_cpu.conj().T) + (noise_var + 1e-12) * eye
    w_ul = torch.empty_like(h_cpu)
    for u in range(num_users):
        hu = h_cpu[:, u : u + 1]
        # Exclude desired user u from interference covariance per Eq. 12
        interf_cov = total_cov - user_power_w * (hu @ hu.conj().T)
        w_ul[:, u : u + 1] = torch.linalg.solve(interf_cov, hu)
    return w_ul.to(h_hat.dtype)


def rzf_precoding_vectors(
    h_hat: torch.Tensor,
    regularization: float = 1.0,
) -> torch.Tensor:
    """Compute unit-norm downlink RZF precoding vectors (Eq. 20).

    Args:
        h_hat: Estimated downlink channel matrix of shape (W, U), complex.
        regularization: Regularization parameter nu.

    Returns:
        Precoding matrix W_DL of shape (W, U), each column unit L2 norm.
    """
    h_cpu = h_hat.detach().to(device="cpu", dtype=torch.complex128)
    num_antennas, _ = h_cpu.shape
    eye = torch.eye(num_antennas, dtype=torch.complex128)
    gram = h_cpu @ h_cpu.conj().T + max(regularization, 1e-8) * eye
    raw = torch.linalg.solve(gram, h_cpu)
    norms = torch.linalg.norm(raw, dim=0, keepdim=True).clamp(min=1e-12)
    return (raw / norms).to(h_hat.dtype)


def svd_precoding_vectors(
    h_hat: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute SVD precoding vectors for the SAC-ST-SQA benchmark.

    Returns:
        U_left (W, min(W, U)) and singular values s (min(W, U),).
    """
    h_cpu = h_hat.detach().to(device="cpu", dtype=torch.complex128)
    u_left, singular_values, _ = torch.linalg.svd(h_cpu, full_matrices=False)
    return u_left.to(h_hat.dtype), singular_values.real.to(torch.float32)


@dataclass
class TransmissionStats:
    rates_bps: torch.Tensor  # (U,)
    data_sizes_bits: torch.Tensor  # (U,)
    delays_ms: torch.Tensor  # (U,)
    sinr_linear: torch.Tensor  # (U,)
    avg_sinr_db: float


class MassiveMIMOChannel:
    """Simulates multi-user mMIMO UL (L-MMSE) and DL (RZF) links."""

    def __init__(self, cfg: ChannelConfig):
        self.cfg = cfg

    @property
    def user_power_w(self) -> float:
        return dbm_to_watt(self.cfg.user_power_dbm)

    @property
    def effective_bs_power_w(self) -> float:
        """Convert bs_power_dbm to Watts with physical safeguard.

        Note: Paper Section VI-A lists P_BS = 100 dBm (1e7 W), which is far above
        typical BS budgets (~40-50 dBm, 10-100 W). We cap at 100 W only when computing
        link budgets so SNR sweeps stay numerically meaningful while keeping the
        exact configured value in ``self.cfg.bs_power_dbm``.
        """
        raw = dbm_to_watt(self.cfg.bs_power_dbm)
        return min(raw, 100.0)

    def path_loss(self, distance_m: Optional[float] = None) -> float:
        d = self.cfg.distance_m if distance_m is None else distance_m
        return float(d ** (-self.cfg.path_loss_exponent))

    def noise_variance(self, snr_db: Optional[float] = None) -> float:
        """Compute sigma_n^2 matching requested SNR (in dB) given P_S and path loss."""
        snr = self.cfg.snr_db if snr_db is None else snr_db
        snr_lin = 10.0 ** (snr / 10.0)
        # Normalize channel power gain so SNR directly controls signal-to-noise ratio.
        return float(max(self.user_power_w * self.path_loss() / snr_lin, 1e-18))

    def sample_channel(
        self,
        num_users: Optional[int] = None,
        channel_type: Optional[str] = None,
        csi_error_var: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate true channel H and estimated channel H_hat (both shape (W, U))."""
        u = self.cfg.num_users if num_users is None else num_users
        w = self.cfg.num_antennas
        ctype = (self.cfg.channel_type if channel_type is None else channel_type).lower()
        sigma_e2 = self.cfg.csi_error_var if csi_error_var is None else csi_error_var

        if ctype == "awgn":
            # Assign distinct ULA steering vectors across users so the mMIMO AWGN
            # channel remains full-rank (no artificial rank-1 collapse as U grows).
            ant_idx = torch.arange(w, dtype=torch.float32).unsqueeze(1)
            user_idx = torch.arange(u, dtype=torch.float32).unsqueeze(0)
            phase = 2.0 * math.pi * ant_idx * user_idx / max(w, u)
            h_true = torch.complex(torch.cos(phase), torch.sin(phase)).to(torch.complex64)
        elif ctype == "rayleigh":
            h_true = _complex_normal((w, u), std=1.0)
        elif ctype == "rician":
            k = self.cfg.rician_factor
            # Paper states mu = zeta_r / (zeta_r + 1), sigma = 1 / (zeta_r + 1);
            # using sqrt maintains unit average power E[|h|^2] = mu^2 + sigma^2 = 1.
            mu = math.sqrt(k / (k + 1.0))
            sigma = math.sqrt(1.0 / (k + 1.0))
            los = torch.full((w, u), mu, dtype=torch.complex64)
            nlos = _complex_normal((w, u), std=sigma)
            h_true = los + nlos
        else:
            raise ValueError(f"Unsupported channel type: {ctype}")

        if sigma_e2 > 0.0 and ctype != "awgn":
            delta_h = _complex_normal((w, u), std=math.sqrt(sigma_e2))
            h_hat = h_true + delta_h
        else:
            h_hat = h_true.clone()
        return h_true, h_hat

    def transmit_uplink(
        self,
        tx_symbols: torch.Tensor,
        h_true: torch.Tensor,
        h_hat: torch.Tensor,
        bandwidths_hz: Optional[torch.Tensor] = None,
        snr_db: Optional[float] = None,
        symbol_counts: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, TransmissionStats]:
        """Pass user complex symbols through UL mMIMO channel + L-MMSE reception.

        Args:
            tx_symbols: Complex tensor of shape (U, N_max).
            h_true: True channel (W, U), complex.
            h_hat: Estimated channel (W, U), complex.
            bandwidths_hz: Per-user allocated UL bandwidth (U,).
            snr_db: Override SNR in dB.
            symbol_counts: Number of symbols transmitted per user (U,).

        Returns:
            rx_symbols: Estimated complex symbols (U, N_max) on tx_symbols.device.
            stats: Uplink rates, data sizes, delays (ms), and SINRs.
        """
        orig_device = tx_symbols.device
        x = tx_symbols.to(device="cpu", dtype=torch.complex64)
        h_t = h_true.to(device="cpu", dtype=torch.complex64)
        h_e = h_hat.to(device="cpu", dtype=torch.complex64)

        num_users, n_max = x.shape
        num_antennas = h_t.shape[0]
        p_s = self.user_power_w
        pl = self.path_loss()
        snr = self.cfg.snr_db if snr_db is None else snr_db
        snr_lin = 10.0 ** (snr / 10.0)
        # Match effective per-symbol noise power to SNR after power normalization E[|x|^2] <= P_S
        noise_var_eff = float(max(p_s * pl / snr_lin, 1e-18))

        # Power-normalize each user's signal to E[|x|^2] <= P_S (Section III-B)
        sig_power = (x.abs() ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = torch.sqrt(torch.tensor(p_s, dtype=torch.float32) / sig_power)
        x_tx = x * scale

        # Received signal Y = H_UL X + N (Eq. 11) with channel scaling sqrt(pl)
        rx_sig = math.sqrt(pl) * (h_t @ x_tx)
        noise = _complex_normal((num_antennas, n_max), std=math.sqrt(noise_var_eff))
        y = rx_sig + noise

        # L-MMSE receive beamformer (Eq. 12)
        w_ul = lmmse_receive_vectors(h_e, user_power_w=p_s * pl, noise_var=noise_var_eff)
        # Estimated signal x_hat = W^H Y (Eq. 13-14)
        x_hat_scaled = w_ul.conj().T @ y
        # Equalize desired gain per user so JSC decoder receives unit-scale symbols
        eff_diag = (w_ul.conj() * h_e).sum(dim=0) * math.sqrt(pl)
        eff_gain = eff_diag.unsqueeze(-1).where(eff_diag.abs().unsqueeze(-1) > 1e-8, torch.ones_like(eff_diag).unsqueeze(-1))
        x_hat = (x_hat_scaled / eff_gain) / scale

        # Compute uplink SINR and rate (Eq. 15)
        gains = (h_t.conj().T @ w_ul).abs() ** 2  # (U_tx, U_rx) -> transpose below
        gains = gains.T  # gains[u, j] = |h_j^H w_u|^2
        desired = p_s * pl * torch.diag(gains)
        interf = p_s * pl * (gains.sum(dim=1) - torch.diag(gains))
        noise_term = noise_var_eff * (w_ul.abs() ** 2).sum(dim=0).clamp(min=1e-12)
        sinr = desired / (interf + noise_term).clamp(min=1e-18)

        if bandwidths_hz is None:
            bw = torch.full((num_users,), self.cfg.ul_bandwidth_hz / max(1, num_users))
        else:
            bw = bandwidths_hz.detach().to(device="cpu", dtype=torch.float32).clamp(min=1e3)
        rates = bw * torch.log2(1.0 + sinr.clamp(min=1e-12))

        if symbol_counts is None:
            sym_cnt = torch.full((num_users,), float(n_max), dtype=torch.float32)
        else:
            sym_cnt = symbol_counts.detach().to(device="cpu", dtype=torch.float32)
        data_bits = sym_cnt * self.cfg.bits_per_symbol
        delays_ms = (data_bits / rates.clamp(min=1.0)) * 1000.0

        stats = TransmissionStats(
            rates_bps=rates,
            data_sizes_bits=data_bits,
            delays_ms=delays_ms,
            sinr_linear=sinr,
            avg_sinr_db=float(10.0 * torch.log10(sinr.mean().clamp(min=1e-12)).item()),
        )
        return x_hat.to(orig_device), stats

    def transmit_downlink(
        self,
        tx_symbols: torch.Tensor,
        h_true: torch.Tensor,
        h_hat: torch.Tensor,
        bandwidths_hz: Optional[torch.Tensor] = None,
        powers_w: Optional[torch.Tensor] = None,
        snr_db: Optional[float] = None,
        symbol_counts: Optional[torch.Tensor] = None,
        precoding: str = "rzf",
    ) -> Tuple[torch.Tensor, TransmissionStats]:
        """Pass BS answer symbols through DL mMIMO channel + RZF (or SVD) precoding.

        Implements Eqs. 19-20 of Liu & Ratnarajah (2025).
        """
        orig_device = tx_symbols.device
        f = tx_symbols.to(device="cpu", dtype=torch.complex64)
        h_t = h_true.to(device="cpu", dtype=torch.complex64)
        h_e = h_hat.to(device="cpu", dtype=torch.complex64)

        num_users, n_max = f.shape
        pl = self.path_loss()
        snr = self.cfg.snr_db if snr_db is None else snr_db
        snr_lin = 10.0 ** (snr / 10.0)

        p_bs = self.effective_bs_power_w
        if powers_w is None:
            p_dl = torch.full((num_users,), p_bs / max(1, num_users), dtype=torch.float32)
        else:
            p_dl = powers_w.detach().to(device="cpu", dtype=torch.float32).clamp(min=1e-6)

        noise_var_eff = float(max((p_bs / max(1, num_users)) * pl / snr_lin, 1e-18))

        if precoding == "svd":
            u_left, _ = svd_precoding_vectors(h_e)
            w_dl = u_left[:, :num_users]
            if w_dl.shape[1] < num_users:
                pad = rzf_precoding_vectors(h_e, self.cfg.rzf_regularization)
                w_dl = pad
        else:
            w_dl = rzf_precoding_vectors(h_e, self.cfg.rzf_regularization)

        # Normalize per-user symbol vector to comply with allocated P_u^DL
        sig_power = (f.abs() ** 2).mean(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = torch.sqrt(p_dl.unsqueeze(-1) / sig_power)
        f_tx = f * scale

        # Transmit precoded sum: X_BS = sum_u w_u f_u^T -> (W, N_max)
        x_bs = w_dl @ f_tx
        # Received per-user signal: y_u = sqrt(pl) h_u^H X_BS + n_u
        y_dl = math.sqrt(pl) * (h_t.conj().T @ x_bs)
        noise = _complex_normal((num_users, n_max), std=math.sqrt(noise_var_eff))
        y_dl = y_dl + noise

        eff_diag = (h_e.conj() * w_dl).sum(dim=0) * math.sqrt(pl)
        eff_gain = eff_diag.unsqueeze(-1).where(eff_diag.abs().unsqueeze(-1) > 1e-8, torch.ones_like(eff_diag).unsqueeze(-1))
        f_hat = (y_dl / eff_gain) / scale

        # SINR and rate (Eq. 19)
        gains = (h_t.conj().T @ w_dl).abs() ** 2  # gains[u, j] = |h_u^H w_j|^2
        weighted = gains * (p_dl.unsqueeze(0) * pl)
        desired = torch.diag(weighted)
        interf = weighted.sum(dim=1) - desired
        sinr = desired / (interf + noise_var_eff).clamp(min=1e-18)

        if bandwidths_hz is None:
            bw = torch.full((num_users,), self.cfg.dl_bandwidth_hz / max(1, num_users))
        else:
            bw = bandwidths_hz.detach().to(device="cpu", dtype=torch.float32).clamp(min=1e3)
        rates = bw * torch.log2(1.0 + sinr.clamp(min=1e-12))

        if symbol_counts is None:
            sym_cnt = torch.full((num_users,), float(n_max), dtype=torch.float32)
        else:
            sym_cnt = symbol_counts.detach().to(device="cpu", dtype=torch.float32)
        data_bits = sym_cnt * self.cfg.bits_per_symbol
        delays_ms = (data_bits / rates.clamp(min=1.0)) * 1000.0

        stats = TransmissionStats(
            rates_bps=rates,
            data_sizes_bits=data_bits,
            delays_ms=delays_ms,
            sinr_linear=sinr,
            avg_sinr_db=float(10.0 * torch.log10(sinr.mean().clamp(min=1e-12)).item()),
        )
        return f_hat.to(orig_device), stats
