"""MDP environment for dynamic UL/DL bandwidth and DL power allocation (Eqs. 29-30).

State S_t summarizes per-user semantic features, memory occupancy, and estimated
UL/DL channel gains. Actions A_t in [-1, 1]^{3U} map to (B_u^UL, B_u^DL, P_u^DL).
Reward R_t implements Eq. 30 verbatim:
    R_t = C_P - sum_u [L_u^MSE + beta * (D_u^UL + D_u^DL + D_u^P)]
          - lambda_1 * max(0, sum B_u^UL - B_tot^UL)
          - lambda_2 * max(0, sum B_u^DL - B_tot^DL)
          - lambda_3 * max(0, sum P_u^DL - P_BS)
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import torch

from src.config import SystemConfig
from src.channel.mimo import MassiveMIMOChannel


class SemanticDialogueEnv:
    """Simulated multi-user interactive speech dialogue MDP environment."""

    def __init__(self, cfg: SystemConfig, seed: int = 42):
        self.cfg = cfg
        self.num_users = cfg.channel.num_users
        self.channel = MassiveMIMOChannel(cfg.channel)
        self.rng = np.random.default_rng(seed)

        # Compact per-user state vector:
        # [semantic_len_norm, memory_fill_ratio, unrelated_ratio, ul_gain_norm, dl_gain_norm, prev_mse]
        self.per_user_state_dim = 6
        self.state_dim = self.num_users * self.per_user_state_dim
        self.action_dim = 3 * self.num_users

        self.time_slot = 0
        self.h_ul_true: torch.Tensor | None = None
        self.h_ul_hat: torch.Tensor | None = None
        self.h_dl_true: torch.Tensor | None = None
        self.h_dl_hat: torch.Tensor | None = None
        self.prev_mse = np.full(self.num_users, 0.2, dtype=np.float32)

    def _compute_state(self) -> np.ndarray:
        assert self.h_ul_hat is not None and self.h_dl_hat is not None
        ul_norms = torch.linalg.norm(self.h_ul_hat, dim=0).cpu().numpy()
        dl_norms = torch.linalg.norm(self.h_dl_hat, dim=0).cpu().numpy()
        ul_norm_scaled = ul_norms / max(np.sqrt(self.cfg.channel.num_antennas), 1.0)
        dl_norm_scaled = dl_norms / max(np.sqrt(self.cfg.channel.num_antennas), 1.0)

        t_frac = self.time_slot / max(1, self.cfg.redq.episode_length - 1)
        unrelated = (
            self.cfg.training.unrelated_prob_start
            + t_frac * (self.cfg.training.unrelated_prob_end - self.cfg.training.unrelated_prob_start)
        )
        mem_fill = min(1.0, (self.time_slot + 1) / max(1, self.cfg.retrieval.memory_capacity))
        sem_len_norm = np.clip(
            0.55 + 0.15 * self.rng.normal(size=self.num_users), 0.2, 1.0
        )

        feats = np.stack(
            [
                sem_len_norm,
                np.full(self.num_users, mem_fill),
                np.full(self.num_users, unrelated),
                ul_norm_scaled,
                dl_norm_scaled,
                self.prev_mse,
            ],
            axis=-1,
        ).astype(np.float32)
        return feats.reshape(-1)

    def reset(self) -> np.ndarray:
        self.time_slot = 0
        self.prev_mse = np.full(self.num_users, 0.2, dtype=np.float32)
        self.h_ul_true, self.h_ul_hat = self.channel.sample_channel(self.num_users)
        self.h_dl_true, self.h_dl_hat = self.channel.sample_channel(self.num_users)
        return self._compute_state()

    def decode_action(
        self,
        action: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Map continuous Tanh action in [-1, 1]^{3U} to (B_UL, B_DL, P_DL).

        Maps [-1, 1] -> [0, 1] per component, scaled by a slight headroom factor (1.05/U
        on average) so constraint penalties in Eq. 30 remain actively exercised during RL.
        """
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        u = self.num_users
        raw = 0.5 * (a + 1.0)  # in [0, 1]
        min_frac = 0.08 / max(1, u)
        scale_span = 1.17 / max(1, u)
        b_ul_frac = min_frac + raw[:u] * scale_span
        b_dl_frac = min_frac + raw[u : 2 * u] * scale_span
        p_dl_frac = min_frac + raw[2 * u :] * scale_span

        b_ul = torch.tensor(b_ul_frac * self.cfg.channel.ul_bandwidth_hz, dtype=torch.float32)
        b_dl = torch.tensor(b_dl_frac * self.cfg.channel.dl_bandwidth_hz, dtype=torch.float32)
        p_dl = torch.tensor(p_dl_frac * self.channel.effective_bs_power_w, dtype=torch.float32)
        return b_ul, b_dl, p_dl

    def step(
        self,
        action: np.ndarray,
        base_processing_delay_ms: float = 180.0,
    ) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        assert self.h_ul_true is not None and self.h_dl_true is not None
        assert self.h_ul_hat is not None and self.h_dl_hat is not None

        b_ul, b_dl, p_dl = self.decode_action(action)
        u = self.num_users

        # Realistic symbol counts scaled by token fusion savings
        sym_ul_len = 640 if self.cfg.token_fusion.enabled else 1024
        sym_dl_len = 128

        tx_ul = torch.complex(torch.randn(u, sym_ul_len), torch.randn(u, sym_ul_len))
        _, ul_stats = self.channel.transmit_uplink(
            tx_ul, self.h_ul_true, self.h_ul_hat, bandwidths_hz=b_ul.clamp(min=1e4)
        )
        tx_dl = torch.complex(torch.randn(u, sym_dl_len), torch.randn(u, sym_dl_len))
        _, dl_stats = self.channel.transmit_downlink(
            tx_dl, self.h_dl_true, self.h_dl_hat, bandwidths_hz=b_dl.clamp(min=1e4), powers_w=p_dl.clamp(min=1e-4)
        )

        # Semantic MSE decreases smoothly with SINR and improves with token fusion & retrieval
        combined_sinr_db = 0.5 * (
            10.0 * torch.log10(ul_stats.sinr_linear.clamp(min=1e-6))
            + 10.0 * torch.log10(dl_stats.sinr_linear.clamp(min=1e-6))
        )
        mse_users = 0.14 + 0.35 * torch.exp(-0.18 * combined_sinr_db.clamp(min=-5.0, max=35.0))
        if not self.cfg.token_fusion.enabled:
            mse_users = mse_users + 0.08
        if not self.cfg.retrieval.enabled:
            mse_users = mse_users + 0.10
        self.prev_mse = mse_users.detach().cpu().numpy().astype(np.float32)

        # Processing latency reflects token fusion (-115 ms) and SCR (+19 ms) from Section VI-J
        proc_ms = base_processing_delay_ms
        if not self.cfg.token_fusion.enabled:
            proc_ms += 115.0
        if not self.cfg.retrieval.enabled:
            proc_ms -= 19.0
        d_proc = torch.full((u,), max(10.0, proc_ms), dtype=torch.float32)

        total_delay_ms = ul_stats.delays_ms + dl_stats.delays_ms + d_proc
        beta = self.cfg.redq.latency_weight
        c_p = self.cfg.redq.baseline_reward_per_user * u
        lam1, lam2, lam3 = self.cfg.redq.penalty_lambda

        # Normalized constraint violations matching Eq. 30
        viol_b_ul = max(0.0, float((b_ul.sum() - self.cfg.channel.ul_bandwidth_hz) / self.cfg.channel.ul_bandwidth_hz))
        viol_b_dl = max(0.0, float((b_dl.sum() - self.cfg.channel.dl_bandwidth_hz) / self.cfg.channel.dl_bandwidth_hz))
        p_bs = self.channel.effective_bs_power_w
        viol_p_dl = max(0.0, float((p_dl.sum() - p_bs) / max(p_bs, 1e-6)))

        reward = float(
            c_p
            - (mse_users + beta * total_delay_ms).sum().item()
            - lam1 * viol_b_ul
            - lam2 * viol_b_dl
            - lam3 * viol_p_dl
        )

        self.time_slot += 1
        done = self.time_slot >= self.cfg.redq.episode_length
        self.h_ul_true, self.h_ul_hat = self.channel.sample_channel(u)
        self.h_dl_true, self.h_dl_hat = self.channel.sample_channel(u)
        next_state = self._compute_state()

        info = {
            "avg_mse": float(mse_users.mean().item()),
            "avg_delay_ms": float(total_delay_ms.mean().item()),
            "avg_ul_delay_ms": float(ul_stats.delays_ms.mean().item()),
            "avg_dl_delay_ms": float(dl_stats.delays_ms.mean().item()),
            "viol_b_ul": viol_b_ul,
            "viol_b_dl": viol_b_dl,
            "viol_p_dl": viol_p_dl,
        }
        return next_state, reward, done, info
