"""Configuration matching Liu & Ratnarajah, IEEE TNSE Vol. 12, No. 5, 2025.

All default values in ``paper_config()`` mirror Section VI-A of the paper.
``fast_sim_config()`` provides compact neural dimensions for fast CPU/MPS
verification on local machines while preserving every equation and workflow.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Literal, Tuple
import json
import yaml


ChannelType = Literal["awgn", "rayleigh", "rician"]
JSCType = Literal["lstm", "gru", "tcn", "tcn_attn", "transformer", "mlp"]


@dataclass
class TokenFusionConfig:
    enabled: bool = True
    num_layers: int = 12
    embed_dim: int = 768  # C in paper
    num_heads: int = 12
    num_reduce: int = 60  # N_R per transformer layer (Fig. 2a peak)
    transition_depth: int = 3  # d: prune for l < d, MLERP for l >= d (Fig. 2b)
    linearity_threshold: float = 0.7  # tau_d (Fig. 2b)
    num_pairs: int = 100  # N_P for functional linearity analysis
    num_interp_steps: int = 10  # N_I for functional linearity analysis
    window_size: int = 8  # temporal locality window for BSM matching
    apply_to_passage_only: bool = True


@dataclass
class SemanticConfig:
    codebook_size: int = 100  # K = 100 (HuBERT-base-100)
    unit_embed_dim: int = 128  # discrete unit embedding dim used by JSC / QA
    hubert_dim: int = 768  # C = 768 hidden dim of HuBERT-base
    frame_rate_hz: int = 50  # 20 ms frames -> 50 fps
    passage_unit_range: Tuple[int, int] = (1500, 2000)  # 30-40 s passages
    question_unit_range: Tuple[int, int] = (150, 250)  # 3-5 s questions
    answer_unit_range: Tuple[int, int] = (40, 80)
    dropout: float = 0.1
    learning_rate: float = 1e-4
    epochs: int = 20  # E_S = 20
    # Pretrained model identifiers (used when backend="pretrained")
    hubert_model_name: str = "facebook/hubert-base-ls960"
    roberta_model_name: str = "roberta-base"
    qa_model_name: str = "google/long-t5-tglobal-base"
    whisper_model_name: str = "openai/whisper-large-v2"


@dataclass
class MemoryRetrievalConfig:
    enabled: bool = True
    memory_capacity: int = 10  # M = 10 queue length per user
    top_g: int = 10  # G = 10
    max_input_length: int = 4096  # L_max = 4096 tokens
    cls_dim: int = 768  # RoBERTa [CLS] vector dimension
    cnn_channels: int = 128
    encoder_layers: int = 2  # lightweight bi-encoder depth (fast mode)
    encoder_heads: int = 4
    xi_1: float = 0.5  # KD loss weight 1 (Eq. 23)
    xi_2: float = 0.5  # KD loss weight 2 (Eq. 23)
    num_negatives: int = 4  # N_nc negative contexts in NLL (Eq. 24)


@dataclass
class ChannelConfig:
    channel_type: ChannelType = "rician"
    num_antennas: int = 64  # W = 64 BS antennas
    num_users: int = 5  # U = 5 users
    distance_m: float = 100.0  # d_{u,t} = 100 m
    path_loss_exponent: float = 3.0  # alpha = 3
    rician_factor: float = 2.0  # zeta_r = 2
    csi_error_var: float = 0.1  # sigma_e^2 = 0.1
    snr_db: float = 18.0  # default SNR = 18 dB
    ul_bandwidth_hz: float = 20e6  # B_tot^UL = 20 MHz
    dl_bandwidth_hz: float = 20e6  # B_tot^DL = 20 MHz
    user_power_dbm: float = 20.0  # P_S = 20 dBm
    # Paper Section VI-A reports PBS = 100 dBm (likely a typo for dBm vs mW/W in the text).
    # We keep the exact reported field and allow overriding in experiments.
    bs_power_dbm: float = 100.0  # P_BS
    bits_per_symbol: float = 32.0  # delta_s = 32 bits per complex symbol
    rzf_regularization: float = 1.0  # nu in Eq. 20
    # Traditional baseline symbol counts reported in Table II
    trad_symbols_79_7s: int = 571_077
    trad_symbols_127_8s: int = 941_714


@dataclass
class JSCConfig:
    jsc_type: JSCType = "lstm"
    # UL LSTM-based JSC (Section VI-A-2)
    ul_embed_dim: int = 128
    ul_hidden_1: int = 128
    ul_hidden_2: int = 64
    ul_latent_dim: int = 64  # projected real dim -> ul_latent_dim // 2 complex symbols per step
    # DL LSTM-based JSC (Section VI-A-2)
    dl_embed_dim: int = 64
    dl_hidden_1: int = 64
    dl_hidden_2: int = 32
    dl_latent_dim: int = 32
    # TCN-based JSC extension (dilated residual 1D convolutions)
    tcn_channels_ul: Tuple[int, ...] = (128, 64)
    tcn_channels_dl: Tuple[int, ...] = (64, 32)
    tcn_kernel_size: int = 3
    # Transformer JSC baseline (Section VI-A-4)
    tr_layers: int = 2
    tr_heads: int = 4
    # MLP JSC baseline (Section VI-A-4)
    ul_mlp_hidden: Tuple[int, ...] = (256, 128, 64)
    dl_mlp_hidden: Tuple[int, ...] = (128, 64, 32)
    # Optimization
    dropout: float = 0.3
    learning_rate: float = 1e-3
    batch_size: int = 64  # B_{Z,J} = 64
    epochs: int = 20  # E_J = 20


@dataclass
class REDQConfig:
    enabled: bool = True
    actor_hidden: Tuple[int, ...] = (2048, 1024, 512, 256)
    critic_hidden: Tuple[int, ...] = (1024, 512, 256)
    ensemble_size: int = 10  # J = 10 Q-networks
    subset_size: int = 3  # |F| = 3 random subset
    soft_update_rho: float = 0.005  # rho = 0.005
    actor_lr: float = 1e-4  # eps_A
    critic_lr: float = 1e-3  # eps_Q
    gamma: float = 0.95  # discount factor
    num_episodes: int = 1000  # N_e
    episode_length: int = 10  # T_E time slots per episode
    utd_ratio: int = 5  # N_T update steps per interaction
    replay_capacity: int = 20_000  # |O|
    prefill_steps: int = 1000
    batch_size: int = 128  # |B|
    latency_weight: float = 2e-4  # beta = 2e-4 (scales ms latency against ~0.2 MSE)
    penalty_lambda: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # lambda_1,2,3 (Fig. 2c)
    baseline_reward_per_user: float = 5.0  # C_P = 5 * U


@dataclass
class TrainingConfig:
    time_slots_per_round: int = 10  # T_I = 10
    unrelated_prob_start: float = 0.0  # linear ramp 0% -> 90%
    unrelated_prob_end: float = 0.9
    end_to_end_enabled: bool = True
    end_to_end_epochs: int = 10  # E_T = 10
    end_to_end_lr: float = 1e-4
    seed: int = 42
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"


@dataclass
class SystemConfig:
    mode: Literal["simulation", "pretrained"] = "simulation"
    token_fusion: TokenFusionConfig = field(default_factory=TokenFusionConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)
    retrieval: MemoryRetrievalConfig = field(default_factory=MemoryRetrievalConfig)
    channel: ChannelConfig = field(default_factory=ChannelConfig)
    jsc: JSCConfig = field(default_factory=JSCConfig)
    redq: REDQConfig = field(default_factory=REDQConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_yaml(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def paper_config() -> SystemConfig:
    """Exact hyperparameter configuration from IEEE TNSE 2025, Section VI-A."""
    return SystemConfig()


def fast_sim_config() -> SystemConfig:
    """Compact configuration for fast CPU/MPS verification on local machines.

    Preserves every mathematical operator, algorithm step, and architectural
    stage while scaling hidden dimensions and sequence lengths for rapid runs.
    """
    return SystemConfig(
        mode="simulation",
        token_fusion=TokenFusionConfig(
            enabled=True,
            num_layers=12,
            embed_dim=64,
            num_heads=4,
            num_reduce=4,
            transition_depth=3,
            linearity_threshold=0.7,
            num_pairs=20,
            num_interp_steps=8,
            window_size=6,
        ),
        semantic=SemanticConfig(
            codebook_size=100,
            unit_embed_dim=32,
            hubert_dim=64,
            passage_unit_range=(48, 64),
            question_unit_range=(12, 18),
            answer_unit_range=(8, 12),
            epochs=4,
        ),
        retrieval=MemoryRetrievalConfig(
            enabled=True,
            memory_capacity=10,
            top_g=10,
            max_input_length=160,
            cls_dim=64,
            cnn_channels=32,
            encoder_layers=2,
            encoder_heads=4,
            xi_1=0.5,
            xi_2=0.5,
            num_negatives=3,
        ),
        channel=ChannelConfig(
            channel_type="rician",
            num_antennas=64,
            num_users=5,
            snr_db=18.0,
        ),
        jsc=JSCConfig(
            jsc_type="lstm",
            ul_embed_dim=32,
            ul_hidden_1=32,
            ul_hidden_2=16,
            ul_latent_dim=16,
            dl_embed_dim=16,
            dl_hidden_1=16,
            dl_hidden_2=8,
            dl_latent_dim=8,
            tcn_channels_ul=(32, 16),
            tcn_channels_dl=(16, 8),
            tcn_kernel_size=3,
            tr_layers=2,
            tr_heads=4,
            ul_mlp_hidden=(64, 32, 16),
            dl_mlp_hidden=(32, 16, 8),
            dropout=0.2,
            learning_rate=2e-3,
            batch_size=16,
            epochs=4,
        ),
        redq=REDQConfig(
            enabled=True,
            actor_hidden=(128, 64),
            critic_hidden=(128, 64),
            ensemble_size=10,
            subset_size=3,
            num_episodes=60,
            episode_length=10,
            utd_ratio=3,
            replay_capacity=4000,
            prefill_steps=80,
            batch_size=32,
        ),
        training=TrainingConfig(
            time_slots_per_round=10,
            end_to_end_epochs=3,
            seed=42,
            device="auto",
        ),
    )
