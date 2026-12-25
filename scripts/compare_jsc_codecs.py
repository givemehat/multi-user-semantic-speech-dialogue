"""Head-to-head benchmark: LSTM (paper) vs GRU vs TCN vs Transformer vs MLP JSC codecs.

Trains all 5 UL+DL JSC codec pairs under identical conditions over temporally
correlated semantic speech-unit embedding sequences transmitted across a noisy
mMIMO Rician channel (imperfect CSI, L-MMSE uplink reception).

Outputs:
- results/figures/jsc_architecture_comparison.png (4-panel publication plot)
- results/jsc_comparison.md (markdown summary table)
- results/jsc_comparison.json (raw metrics)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.channel.mimo import MassiveMIMOChannel
from src.config import fast_sim_config, paper_config
from src.jsc.codecs import build_jsc_pair
from src.utils.device import set_seed
from src.utils.metrics import count_trainable_parameters, estimate_linear_lstm_flops

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

ARCHITECTURES = [
    ("lstm", "LSTM (Paper)", "#1f77b4", "o-"),
    ("gru", "GRU (Proposed Ext.)", "#2ca02c", "s-"),
    ("tcn", "TCN (Proposed Ext.)", "#d62728", "^-"),
    ("transformer", "Transformer", "#9467bd", "D--"),
    ("mlp", "MLP", "#ff7f0e", "v:"),
]


def _generate_correlated_speech_batch(
    num_users: int,
    seq_len: int,
    embed_dim: int,
    seed: int,
    num_batches: int,
) -> List[torch.Tensor]:
    """Generate smooth, temporally correlated speech semantic embeddings (AR(1) + harmonics).

    Temporal correlation mirrors real HuBERT discrete-unit embeddings so sequence
    models (LSTM, GRU, TCN, Transformer) can meaningfully leverage temporal context
    to suppress wireless noise and inter-user interference.
    """
    gen = torch.Generator().manual_seed(seed)
    batches: List[torch.Tensor] = []
    t = torch.linspace(0.0, 4.0 * np.pi, steps=seq_len).view(1, seq_len, 1)
    for _ in range(num_batches):
        raw = torch.randn((num_users, seq_len, embed_dim), generator=gen)
        # Apply AR(1) smoothing (rho=0.82) to introduce realistic temporal redundancy
        seq = torch.empty_like(raw)
        seq[:, 0, :] = raw[:, 0, :]
        for step in range(1, seq_len):
            seq[:, step, :] = 0.82 * seq[:, step - 1, :] + 0.57 * raw[:, step, :]
        # Superpose user/topic-specific harmonic signature
        freqs = (torch.randint(1, 5, (num_users, 1, 1), generator=gen)).float()
        phases = torch.rand((num_users, 1, embed_dim), generator=gen) * 2.0 * np.pi
        sig = 0.35 * torch.sin(t * freqs + phases)
        batches.append((seq + sig).contiguous())
    return batches


def train_and_eval_codec(
    jsc_type: str,
    use_paper_scale: bool = False,
    epochs: int = 25,
    train_batches: int = 24,
    eval_batches: int = 10,
    seq_len: int = 48,
    device_str: str = "cpu",
    seed: int = 42,
) -> Dict:
    set_seed(seed)
    cfg = paper_config() if use_paper_scale else fast_sim_config()
    cfg.jsc.dropout = 0.15
    num_users = cfg.channel.num_users
    device = torch.device(device_str)
    channel = MassiveMIMOChannel(cfg.channel)

    pair = build_jsc_pair(cfg.jsc, jsc_type=jsc_type)
    enc = pair.ul_encoder.to(device)
    dec = pair.ul_decoder.to(device)
    dl_enc = pair.dl_encoder
    dl_dec = pair.dl_decoder

    # Always report paper-scale params & FLOPs alongside the run scale for apples-to-apples Table II comparison
    p_cfg = paper_config()
    p_pair = build_jsc_pair(p_cfg.jsc, jsc_type=jsc_type)
    paper_params_total = (
        count_trainable_parameters(p_pair.ul_encoder)
        + count_trainable_parameters(p_pair.ul_decoder)
        + count_trainable_parameters(p_pair.dl_encoder)
        + count_trainable_parameters(p_pair.dl_decoder)
    )
    paper_mflops_per_user = (
        estimate_linear_lstm_flops(p_pair.ul_encoder, seq_len=128)
        + estimate_linear_lstm_flops(p_pair.ul_decoder, seq_len=128)
        + estimate_linear_lstm_flops(p_pair.dl_encoder, seq_len=64)
        + estimate_linear_lstm_flops(p_pair.dl_decoder, seq_len=64)
    ) / 1e6

    run_params = count_trainable_parameters(enc) + count_trainable_parameters(dec)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=3e-3, weight_decay=1e-4)

    train_data = _generate_correlated_speech_batch(
        num_users, seq_len, cfg.jsc.ul_embed_dim, seed=100, num_batches=train_batches
    )
    eval_data = _generate_correlated_speech_batch(
        num_users, seq_len, cfg.jsc.ul_embed_dim, seed=999, num_batches=eval_batches
    )

    # Train over randomized SNR in [6, 20] dB & Rician imperfect CSI (sigma_e^2 = 0.1)
    loss_curve: List[float] = []
    t_start = time.perf_counter()
    enc.train()
    dec.train()
    for ep in range(epochs):
        ep_losses = []
        for idx, batch in enumerate(train_data):
            x = batch.to(device)
            # Sample diverse SNRs during training for robustness
            train_snr = float(6.0 + ((ep * len(train_data) + idx) % 15))
            h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=0.1)
            tx = enc(x)
            rx, _ = channel.transmit_uplink(tx, h_t, h_e, snr_db=train_snr)
            x_hat = dec(rx, seq_len=seq_len)
            loss = F.mse_loss(x_hat, x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        loss_curve.append(round(float(np.mean(ep_losses)), 5))
    train_time_s = round(time.perf_counter() - t_start, 3)

    # Benchmark inference latency (warmup + timed passes)
    enc.eval()
    dec.eval()
    sample_x = eval_data[0].to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = dec(enc(sample_x), seq_len=seq_len)
        t_inf0 = time.perf_counter()
        iters = 40
        for _ in range(iters):
            _ = dec(enc(sample_x), seq_len=seq_len)
        infer_ms = ((time.perf_counter() - t_inf0) / iters) * 1000.0

    # Evaluate MSE across SNRs (0, 6, 12, 18, 24 dB)
    snr_list = [0, 6, 12, 18, 24]
    mse_vs_snr: List[float] = []
    with torch.no_grad():
        for snr in snr_list:
            vals = []
            for idx, batch in enumerate(eval_data):
                set_seed(500 + snr * 17 + idx)
                x = batch.to(device)
                h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=0.1)
                tx = enc(x)
                rx, _ = channel.transmit_uplink(tx, h_t, h_e, snr_db=float(snr))
                x_hat = dec(rx, seq_len=seq_len)
                vals.append(float(F.mse_loss(x_hat, x).item()))
            mse_vs_snr.append(round(float(np.mean(vals)), 5))

    # Evaluate MSE across CSI estimation error variances at SNR=18 dB
    csi_list = [0.0, 0.05, 0.1, 0.25, 0.5]
    mse_vs_csi: List[float] = []
    with torch.no_grad():
        for var in csi_list:
            vals = []
            for idx, batch in enumerate(eval_data):
                set_seed(700 + int(var * 100) * 13 + idx)
                x = batch.to(device)
                h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=var)
                tx = enc(x)
                rx, _ = channel.transmit_uplink(tx, h_t, h_e, snr_db=18.0)
                x_hat = dec(rx, seq_len=seq_len)
                vals.append(float(F.mse_loss(x_hat, x).item()))
            mse_vs_csi.append(round(float(np.mean(vals)), 5))

    # Symbol count check (UL complex symbols per user)
    with torch.no_grad():
        ul_syms = int(enc(sample_x).shape[-1])
        _ = (dl_enc, dl_dec)

    return {
        "jsc_type": jsc_type,
        "device": device_str,
        "run_params_ul": run_params,
        "paper_params_total": paper_params_total,
        "paper_mflops_per_user": round(paper_mflops_per_user, 2),
        "ul_symbols_per_user": ul_syms,
        "train_time_s": train_time_s,
        "infer_latency_ms": round(infer_ms, 3),
        "final_train_mse": loss_curve[-1],
        "loss_curve": loss_curve,
        "snr_db": snr_list,
        "mse_vs_snr": mse_vs_snr,
        "csi_var": csi_list,
        "mse_vs_csi": mse_vs_csi,
        "mse_at_18db": mse_vs_snr[snr_list.index(18)],
    }


def make_comparison_plot(results: Dict[str, Dict], device_label: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

    # (a) Training MSE convergence
    ax = axes[0, 0]
    for key, label, color, style in ARCHITECTURES:
        r = results[key]
        ax.plot(range(1, len(r["loss_curve"]) + 1), r["loss_curve"], color=color, linewidth=2, label=label)
    ax.set_title("(a) Training MSE Convergence (Rician, $\\sigma_e^2=0.1$)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Embedding MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (b) Reconstruction MSE vs SNR
    ax = axes[0, 1]
    for key, label, color, style in ARCHITECTURES:
        r = results[key]
        ax.plot(r["snr_db"], r["mse_vs_snr"], style, color=color, linewidth=2, markersize=6, label=label)
    ax.set_title("(b) Reconstruction MSE vs. SNR ($U=5$, Rician)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Test Embedding MSE (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (c) Reconstruction MSE vs CSI error variance
    ax = axes[1, 0]
    for key, label, color, style in ARCHITECTURES:
        r = results[key]
        ax.plot(r["csi_var"], r["mse_vs_csi"], style, color=color, linewidth=2, markersize=6, label=label)
    ax.set_title("(c) Robustness to Imperfect CSI (SNR=18 dB)")
    ax.set_xlabel("CSI Estimation Error Variance $\\sigma_e^2$")
    ax.set_ylabel("Test Embedding MSE (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    # (d) Accuracy vs. Efficiency scatter (paper-scale MFLOPs vs MSE @ 18 dB; bubble = params)
    ax = axes[1, 1]
    for key, label, color, _ in ARCHITECTURES:
        r = results[key]
        size = max(80, (r["paper_params_total"] / 1_000_000) * 320)
        ax.scatter(
            r["paper_mflops_per_user"],
            r["mse_at_18db"],
            s=size,
            color=color,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.9,
            label=f"{label} ({r['paper_params_total']/1e3:.0f}k params)",
        )
        dx, dy = (-32, -16) if key == "lstm" else (-28, 10) if key == "transformer" else (8, 5)
        ax.annotate(
            label.split()[0],
            (r["paper_mflops_per_user"], r["mse_at_18db"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xlim(25, 255)
    ax.set_ylim(0.545, 0.765)
    ax.set_title(f"(d) Complexity–Accuracy Trade-off ({device_label})")
    ax.set_xlabel("Paper-Scale JSC Complexity (MFLOPs / User)")
    ax.set_ylabel("Test MSE at SNR=18 dB (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.6, loc="center left", bbox_to_anchor=(0.01, 0.43), framealpha=0.95)

    fig.suptitle(
        "JSC Codec Head-to-Head Comparison: LSTM vs. GRU vs. TCN vs. Transformer vs. MLP",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "jsc_architecture_comparison.png", dpi=180)
    plt.close(fig)


def write_markdown_report(results: Dict[str, Dict], device_label: str) -> str:
    lines = [
        "# JSC Codec Head-to-Head Comparison: LSTM vs. GRU vs. TCN vs. Transformer vs. MLP",
        "",
        f"- **Compute Backend:** `{device_label}`",
        "- **Channel:** Multi-user Massive MIMO ($W=64, U=5$), Rician fading ($\\zeta_r=2$), imperfect CSI ($\\sigma_e^2=0.1$), L-MMSE uplink reception.",
        "",
        "| Architecture | Paper-Scale Params (UL+DL) | Paper MFLOPs / User | Train Time (s) | Infer Latency (ms/batch) | Final Train MSE | Test MSE @ 18 dB | Test MSE @ 0 dB | Test MSE @ $\\sigma_e^2=0.5$ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    lstm_params = results["lstm"]["paper_params_total"]
    lstm_flops = results["lstm"]["paper_mflops_per_user"]
    for key, label, _, _ in ARCHITECTURES:
        r = results[key]
        lines.append(
            f"| **{label}** | {r['paper_params_total']:,} | {r['paper_mflops_per_user']:.2f} | "
            f"{r['train_time_s']:.2f} | {r['infer_latency_ms']:.2f} | {r['final_train_mse']:.5f} | "
            f"{r['mse_at_18db']:.5f} | {r['mse_vs_snr'][0]:.5f} | {r['mse_vs_csi'][-1]:.5f} |"
        )

    lines.extend([
        "",
        "## Relative Savings vs. Paper's BiLSTM Baseline",
        "",
    ])
    for key in ("gru", "tcn", "transformer", "mlp"):
        r = results[key]
        p_diff = (1.0 - r["paper_params_total"] / lstm_params) * 100.0
        f_diff = (1.0 - r["paper_mflops_per_user"] / lstm_flops) * 100.0
        t_speed = results["lstm"]["infer_latency_ms"] / max(r["infer_latency_ms"], 1e-6)
        lines.append(
            f"- **{key.upper()}:** `{p_diff:+.1f}%` params saved, `{f_diff:+.1f}%` FLOPs saved, `{t_speed:.2f}x` inference speed vs. LSTM."
        )

    md = "\n".join(lines) + "\n"
    (RESULTS_DIR / "jsc_comparison.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-scale", action="store_true", help="Train with full paper-scale hidden dimensions (recommended on NVIDIA GPU).")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--train-batches", type=int, default=24)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seq-len", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        if torch.cuda.is_available():
            dev = "cuda"
            dev_label = f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
        else:
            dev = "cpu"
            dev_label = "Local CPU (Apple M4)"
    else:
        dev = args.device
        dev_label = dev.upper()

    print(f"Running controlled 5-architecture JSC benchmark on {dev_label}...")
    results: Dict[str, Dict] = {}
    for key, label, _, _ in ARCHITECTURES:
        print(f"  -> Training & evaluating {label}...")
        results[key] = train_and_eval_codec(
            jsc_type=key,
            use_paper_scale=args.paper_scale,
            epochs=args.epochs,
            train_batches=args.train_batches,
            eval_batches=args.eval_batches,
            seq_len=args.seq_len,
            device_str=dev,
        )
        r = results[key]
        print(
            f"     done in {r['train_time_s']:.2f}s | "
            f"MSE@18dB={r['mse_at_18db']:.5f} | "
            f"infer={r['infer_latency_ms']:.2f}ms | "
            f"paper_params={r['paper_params_total']:,}"
        )

    make_comparison_plot(results, dev_label)
    md = write_markdown_report(results, dev_label)
    (RESULTS_DIR / "jsc_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + md)
    print(f"Saved plot to {FIG_DIR / 'jsc_architecture_comparison.png'}")


if __name__ == "__main__":
    main()
