"""Real human speech benchmark using pretrained HuBERT-base-ls960 + mMIMO Rician channel.

Steps:
1. Loads real human speech utterances from LibriSpeech ASR dummy validation split
   (``hf-internal-testing/librispeech_asr_dummy``, ~10 MB).
2. Runs pretrained ``facebook/hubert-base-ls960`` (on Apple MPS / CUDA / CPU) to extract
   real 768-dim semantic speech representations (50 fps, 20 ms frames).
3. Measures real 12-layer functional linearity FL_avg(f_l) (Eqs. 3-4, paper Fig. 2b)
   directly on the pretrained HuBERT-base transformer layers.
4. Projects 768-dim -> 128-dim (exact paper UL JSC embedding dimension) via train-only SVD
   (zero data leakage) and standardizes features.
5. Trains & evaluates all 5 JSC codecs (LSTM, GRU, TCN, Transformer, MLP) over the
   multi-user mMIMO Rician channel (W=64, U=5, imperfect CSI, L-MMSE) across multiple
   seeds (reporting mean +/- std of MSE and cosine similarity).

Outputs:
- results/figures/real_hubert_linearity.png
- results/figures/real_speech_jsc_comparison.png
- results/real_speech_jsc_comparison.md
- results/real_speech_jsc_comparison.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.channel.mimo import MassiveMIMOChannel
from src.config import paper_config
from src.jsc.codecs import build_jsc_pair
from src.semantic.token_fusion import compute_functional_linearity, select_transition_depth
from src.utils.device import resolve_device, set_seed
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


def load_real_hubert_embeddings(
    num_clips: int = 60,
    seq_len: int = 96,
    target_dim: int = 128,
    hubert_device: torch.device = torch.device("cpu"),
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float], int]:
    """Extract real HuBERT-base-ls960 embeddings and 12-layer functional linearity scores."""
    from datasets import load_dataset
    from transformers import HubertModel, Wav2Vec2FeatureExtractor

    print(f"[1/4] Loading real LibriSpeech speech clips (n={num_clips})...")
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    # Also fetch real audio bytes cleanly via soundfile
    ds = ds.cast_column("audio", ds.features["audio"].__class__(decode=False))

    import io
    import soundfile as sf

    print(f"[2/4] Loading pretrained facebook/hubert-base-ls960 on {hubert_device}...")
    feat_ext = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    hubert = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(hubert_device)
    hubert.eval()

    # Extract fixed-length real speech semantic sequences (L, 768)
    raw_seqs: List[torch.Tensor] = []
    for i in range(min(num_clips, len(ds))):
        audio_info = ds[i]["audio"]
        wav_np, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=-1)
        if sr != 16000:
            # Simple linear resample fallback (LibriSpeech dummy is already 16 kHz)
            ratio = 16000 / sr
            idx = np.linspace(0, len(wav_np) - 1, int(len(wav_np) * ratio))
            wav_np = np.interp(idx, np.arange(len(wav_np)), wav_np).astype(np.float32)

        inputs = feat_ext(wav_np, sampling_rate=16000, return_tensors="pt")
        inp_vals = inputs.input_values.to(hubert_device)
        with torch.no_grad():
            hidden = hubert(inp_vals).last_hidden_state.squeeze(0).cpu()  # (T, 768)

        if hidden.shape[0] >= seq_len:
            # Center-crop active speech region
            start = (hidden.shape[0] - seq_len) // 2
            raw_seqs.append(hidden[start : start + seq_len].contiguous())
        else:
            pad = torch.zeros(seq_len - hidden.shape[0], hidden.shape[1])
            raw_seqs.append(torch.cat([hidden, pad], dim=0).contiguous())

    # Measure real 12-layer functional linearity FL_avg(f_l) on pretrained HuBERT-base layers
    print("[3/4] Measuring real 12-layer functional linearity on pretrained HuBERT-base...")
    sample_tokens = torch.cat(raw_seqs[:6], dim=0)  # real HuBERT token distribution!
    gen = torch.Generator().manual_seed(42)
    idx_a = torch.randint(0, sample_tokens.shape[0], (40,), generator=gen)
    idx_b = torch.randint(0, sample_tokens.shape[0], (40,), generator=gen)
    real_pairs = [
        (sample_tokens[a].to(hubert_device), sample_tokens[b].to(hubert_device))
        for a, b in zip(idx_a, idx_b)
    ]

    fl_scores: List[float] = []
    for layer in hubert.encoder.layers:
        layer.eval()

        def _fn(t: torch.Tensor, _l=layer) -> torch.Tensor:
            out = _l(t)
            return out[0] if isinstance(out, tuple) else out

        fl_scores.append(round(compute_functional_linearity(_fn, real_pairs, num_interp_steps=8), 4))
    depth = select_transition_depth(fl_scores, threshold=0.7)
    print(f"      Real HuBERT FL_avg: {fl_scores} -> transition depth d={depth}")

    # Free HuBERT weights before training JSC codecs
    del hubert
    if hubert_device.type == "mps":
        torch.mps.empty_cache()

    # Train/test split (75% / 25%), fit mean + SVD projection strictly on train split (no leakage)
    split = int(0.75 * len(raw_seqs))
    train_raw = torch.stack(raw_seqs[:split], dim=0)  # (N_tr, L, 768)
    test_raw = torch.stack(raw_seqs[split:], dim=0)  # (N_te, L, 768)

    flat_tr = train_raw.reshape(-1, 768)
    mean = flat_tr.mean(dim=0, keepdim=True)
    centered_tr = flat_tr - mean
    _, _, v_h = torch.linalg.svd(centered_tr, full_matrices=False)
    proj = v_h[:target_dim].T  # (768, 128)

    tr_proj = (centered_tr @ proj).reshape(train_raw.shape[0], seq_len, target_dim)
    te_proj = ((test_raw.reshape(-1, 768) - mean) @ proj).reshape(test_raw.shape[0], seq_len, target_dim)

    # Standardize per feature using train statistics only
    std = tr_proj.reshape(-1, target_dim).std(dim=0).clamp(min=1e-5)
    tr_proj = (tr_proj / std).contiguous()
    te_proj = (te_proj / std).contiguous()

    # Pack into multi-user batches of U=5
    u = 5
    tr_batches = [tr_proj[i : i + u] for i in range(0, (tr_proj.shape[0] // u) * u, u)]
    te_batches = [te_proj[i : i + u] for i in range(0, (te_proj.shape[0] // u) * u, u)]
    print(f"      Prepared {len(tr_batches)} train batches and {len(te_batches)} test batches (U={u}, L={seq_len}, D={target_dim}).")
    return tr_batches, te_batches, fl_scores, depth


def plot_real_hubert_linearity(fl_scores: List[float], depth: int) -> None:
    plt.figure(figsize=(7.6, 4.4))
    layers = list(range(len(fl_scores)))
    plt.plot(layers, fl_scores, marker="s", linewidth=2.2, color="#2ca02c", label="Pretrained HuBERT-base-ls960")
    plt.axhline(0.7, linestyle="--", color="#d62728", linewidth=1.6, label="Threshold $\\tau_d = 0.70$")
    plt.axvline(depth, linestyle=":", color="#1f77b4", linewidth=1.6, label=f"Detected $d = {depth}$")
    plt.title("Real Pretrained HuBERT-base Layer Functional Linearity (Eqs. 3–4)")
    plt.xlabel("Transformer Layer Index $l$")
    plt.ylabel("$FL_{avg}(f_l)$")
    plt.ylim(0.0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "real_hubert_linearity.png", dpi=180)
    plt.close()


def run_single_seed(
    jsc_type: str,
    train_batches: List[torch.Tensor],
    test_batches: List[torch.Tensor],
    epochs: int,
    seed: int,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    cfg = paper_config()
    cfg.jsc.dropout = 0.15
    num_users = cfg.channel.num_users
    seq_len = train_batches[0].shape[1]
    channel = MassiveMIMOChannel(cfg.channel)

    pair = build_jsc_pair(cfg.jsc, jsc_type=jsc_type)
    enc = pair.ul_encoder.to(device)
    dec = pair.ul_decoder.to(device)

    params_total = (
        count_trainable_parameters(pair.ul_encoder)
        + count_trainable_parameters(pair.ul_decoder)
        + count_trainable_parameters(pair.dl_encoder)
        + count_trainable_parameters(pair.dl_decoder)
    )
    mflops_user = (
        estimate_linear_lstm_flops(pair.ul_encoder, seq_len=128)
        + estimate_linear_lstm_flops(pair.ul_decoder, seq_len=128)
        + estimate_linear_lstm_flops(pair.dl_encoder, seq_len=64)
        + estimate_linear_lstm_flops(pair.dl_decoder, seq_len=64)
    ) / 1e6

    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=2e-3, weight_decay=1e-4)
    loss_curve: List[float] = []
    t0 = time.perf_counter()
    enc.train()
    dec.train()
    for ep in range(epochs):
        ep_losses = []
        for idx, batch in enumerate(train_batches):
            x = batch.to(device)
            train_snr = float(6.0 + ((ep * len(train_batches) + idx) % 15))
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
        loss_curve.append(float(np.mean(ep_losses)))
    train_time_s = time.perf_counter() - t0

    enc.eval()
    dec.eval()
    sample_x = test_batches[0].to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = dec(enc(sample_x), seq_len=seq_len)
        t_inf = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = dec(enc(sample_x), seq_len=seq_len)
        infer_ms = ((time.perf_counter() - t_inf) / iters) * 1000.0

    snr_list = [0, 6, 12, 18, 24]
    mse_snr, cos_snr = [], []
    with torch.no_grad():
        for snr in snr_list:
            ms, cs = [], []
            for idx, batch in enumerate(test_batches):
                set_seed(1000 + snr * 31 + idx + seed)
                x = batch.to(device)
                h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=0.1)
                rx, _ = channel.transmit_uplink(enc(x), h_t, h_e, snr_db=float(snr))
                x_hat = dec(rx, seq_len=seq_len)
                ms.append(float(F.mse_loss(x_hat, x).item()))
                cs.append(float(F.cosine_similarity(x_hat, x, dim=-1).mean().item()))
            mse_snr.append(float(np.mean(ms)))
            cos_snr.append(float(np.mean(cs)))

    csi_list = [0.0, 0.05, 0.1, 0.25, 0.5]
    mse_csi = []
    with torch.no_grad():
        for var in csi_list:
            ms = []
            for idx, batch in enumerate(test_batches):
                set_seed(2000 + int(var * 100) * 19 + idx + seed)
                x = batch.to(device)
                h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=var)
                rx, _ = channel.transmit_uplink(enc(x), h_t, h_e, snr_db=18.0)
                x_hat = dec(rx, seq_len=seq_len)
                ms.append(float(F.mse_loss(x_hat, x).item()))
            mse_csi.append(float(np.mean(ms)))

    return {
        "params_total": params_total,
        "mflops_user": mflops_user,
        "train_time_s": train_time_s,
        "infer_ms": infer_ms,
        "loss_curve": loss_curve,
        "snr_db": snr_list,
        "mse_snr": mse_snr,
        "cos_snr": cos_snr,
        "csi_var": csi_list,
        "mse_csi": mse_csi,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-clips", type=int, default=60)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2025])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    hubert_dev = resolve_device("auto")
    train_batches, test_batches, fl_scores, depth = load_real_hubert_embeddings(
        num_clips=args.num_clips,
        seq_len=args.seq_len,
        target_dim=128,
        hubert_device=hubert_dev,
    )
    plot_real_hubert_linearity(fl_scores, depth)

    jsc_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = (
        f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
        if jsc_dev.type == "cuda"
        else "Local CPU (Apple M4) + HuBERT on MPS"
    )
    print(f"[4/4] Training 5 paper-scale JSC codecs on real HuBERT speech embeddings ({len(args.seeds)} seeds, {args.epochs} epochs)...")

    agg: Dict[str, Dict] = {}
    for key, label, _, _ in ARCHITECTURES:
        seed_runs = [
            run_single_seed(key, train_batches, test_batches, args.epochs, s, jsc_dev)
            for s in args.seeds
        ]
        snr_db = seed_runs[0]["snr_db"]
        csi_var = seed_runs[0]["csi_var"]
        agg[key] = {
            "label": label,
            "params_total": seed_runs[0]["params_total"],
            "mflops_user": round(seed_runs[0]["mflops_user"], 2),
            "train_time_s_mean": round(float(np.mean([r["train_time_s"] for r in seed_runs])), 2),
            "infer_ms_mean": round(float(np.mean([r["infer_ms"] for r in seed_runs])), 2),
            "loss_curve_mean": np.mean([r["loss_curve"] for r in seed_runs], axis=0).round(5).tolist(),
            "snr_db": snr_db,
            "mse_snr_mean": np.mean([r["mse_snr"] for r in seed_runs], axis=0).round(5).tolist(),
            "mse_snr_std": np.std([r["mse_snr"] for r in seed_runs], axis=0).round(5).tolist(),
            "cos_snr_mean": np.mean([r["cos_snr"] for r in seed_runs], axis=0).round(5).tolist(),
            "cos_snr_std": np.std([r["cos_snr"] for r in seed_runs], axis=0).round(5).tolist(),
            "csi_var": csi_var,
            "mse_csi_mean": np.mean([r["mse_csi"] for r in seed_runs], axis=0).round(5).tolist(),
            "mse_csi_std": np.std([r["mse_csi"] for r in seed_runs], axis=0).round(5).tolist(),
        }
        a = agg[key]
        idx18 = snr_db.index(18)
        print(
            f"  -> {label:20s} | params={a['params_total']:,} | MSE@18dB={a['mse_snr_mean'][idx18]:.4f}±{a['mse_snr_std'][idx18]:.4f} "
            f"| Cos@18dB={a['cos_snr_mean'][idx18]:.4f} | infer={a['infer_ms_mean']:.2f}ms"
        )

    # 4-panel figure with error bars
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    ax = axes[0, 0]
    for key, label, color, _ in ARCHITECTURES:
        ax.plot(range(1, args.epochs + 1), agg[key]["loss_curve_mean"], color=color, linewidth=2, label=label)
    ax.set_title("(a) Training MSE on Real HuBERT-base Speech Features")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Embedding MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    ax = axes[0, 1]
    for key, label, color, style in ARCHITECTURES:
        a = agg[key]
        ax.errorbar(a["snr_db"], a["mse_snr_mean"], yerr=a["mse_snr_std"], fmt=style, color=color, linewidth=2, capsize=3, label=label)
    ax.set_title("(b) Test MSE vs. SNR (Real LibriSpeech + HuBERT, 3 seeds)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Test Embedding MSE (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    ax = axes[1, 0]
    for key, label, color, style in ARCHITECTURES:
        a = agg[key]
        ax.errorbar(a["snr_db"], a["cos_snr_mean"], yerr=a["cos_snr_std"], fmt=style, color=color, linewidth=2, capsize=3, label=label)
    ax.set_title("(c) Semantic Cosine Similarity vs. SNR (higher is better)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Cosine Similarity")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    ax = axes[1, 1]
    for key, label, color, style in ARCHITECTURES:
        a = agg[key]
        ax.errorbar(a["csi_var"], a["mse_csi_mean"], yerr=a["mse_csi_std"], fmt=style, color=color, linewidth=2, capsize=3, label=label)
    ax.set_title("(d) Robustness to Imperfect CSI (SNR=18 dB, Real Speech)")
    ax.set_xlabel("CSI Estimation Error Variance $\\sigma_e^2$")
    ax.set_ylabel("Test Embedding MSE (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.3)

    fig.suptitle(
        f"Real Human Speech Benchmark (LibriSpeech + HuBERT-base-ls960) — {dev_label}",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "real_speech_jsc_comparison.png", dpi=180)
    plt.close(fig)

    # Markdown table
    md_lines = [
        "# Real Speech Benchmark: Pretrained HuBERT-base-ls960 + mMIMO Rician Channel",
        "",
        f"- **Dataset:** `hf-internal-testing/librispeech_asr_dummy` ({args.num_clips} real English speech clips, 16 kHz, 75/25 train/test split, train-only SVD 768→128).",
        f"- **Encoder:** Pretrained `facebook/hubert-base-ls960` (detected functional linearity depth `d={depth}`, scores `{fl_scores}`).",
        f"- **Compute:** `{dev_label}`, **{len(args.seeds)} seeds** (`{args.seeds}`), `{args.epochs}` epochs, **full paper-scale JSC dimensions**.",
        "",
        "| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms/batch) | Test MSE @ 18 dB | Cosine Sim @ 18 dB | Test MSE @ 0 dB | Test MSE @ $\\sigma_e^2=0.5$ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label, _, _ in ARCHITECTURES:
        a = agg[key]
        i18 = a["snr_db"].index(18)
        md_lines.append(
            f"| **{label}** | {a['params_total']:,} | {a['mflops_user']:.2f} | {a['infer_ms_mean']:.2f} | "
            f"{a['mse_snr_mean'][i18]:.4f} ± {a['mse_snr_std'][i18]:.4f} | "
            f"{a['cos_snr_mean'][i18]:.4f} ± {a['cos_snr_std'][i18]:.4f} | "
            f"{a['mse_snr_mean'][0]:.4f} ± {a['mse_snr_std'][0]:.4f} | "
            f"{a['mse_csi_mean'][-1]:.4f} ± {a['mse_csi_std'][-1]:.4f} |"
        )
    md = "\n".join(md_lines) + "\n"
    (RESULTS_DIR / "real_speech_jsc_comparison.md").write_text(md, encoding="utf-8")
    (RESULTS_DIR / "real_speech_jsc_comparison.json").write_text(
        json.dumps({"hubert_fl_scores": fl_scores, "hubert_depth": depth, "results": agg}, indent=2),
        encoding="utf-8",
    )
    print("\n" + md)


if __name__ == "__main__":
    main()
