"""Fair 60-epoch real-speech benchmark: 6 JSC codecs + downstream discrete unit accuracy.

Addresses every key reviewer critique:
1. Full convergence for ALL 6 architectures (60 epochs + CosineAnnealingLR).
2. Adds TCN-Attention Hybrid (``tcn_attn``) alongside LSTM, GRU, TCN, Transformer, and MLP.
3. Evaluates downstream semantic fidelity via K=100 Discrete Unit Recovery Accuracy
   (Top-1 and Top-5, exact paper HuBERT-base-100 codebook size!) in addition to MSE and
   cosine similarity.
4. Uses train-only SVD (768->128) and train-only K-means codebook (zero data leakage),
   averaged over 3 random seeds (mean +/- std).

Outputs:
- results/figures/real_speech_fair_6arch.png
- results/real_speech_fair_6arch.md
- results/real_speech_fair_6arch.json
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from src.channel.mimo import MassiveMIMOChannel
from src.config import paper_config
from src.jsc.codecs import build_jsc_pair
from src.utils.device import resolve_device, set_seed
from src.utils.metrics import count_trainable_parameters, estimate_linear_lstm_flops

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

ARCHITECTURES = [
    ("lstm", "LSTM (Paper)", "#1f77b4", "o-"),
    ("gru", "GRU", "#2ca02c", "s-"),
    ("tcn", "TCN", "#d62728", "^-"),
    ("tcn_attn", "TCN-Attn (Hybrid)", "#e377c2", "P-"),
    ("transformer", "Transformer", "#9467bd", "D--"),
    ("mlp", "MLP", "#ff7f0e", "v:"),
]


def _fit_kmeans_torch(x: torch.Tensor, k: int = 100, iters: int = 15, seed: int = 42) -> torch.Tensor:
    """Deterministic PyTorch K-means returning centroids (K, D)."""
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    perm = torch.randperm(n, generator=gen)[:k]
    centroids = x[perm].clone()
    for _ in range(iters):
        dists = torch.cdist(x, centroids)
        assign = dists.argmin(dim=-1)
        for c in range(k):
            mask = assign == c
            if mask.any():
                centroids[c] = x[mask].mean(dim=0)
    return centroids


def load_real_speech_with_codebook(
    num_clips: int = 73,
    seq_len: int = 96,
    target_dim: int = 128,
    codebook_k: int = 100,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
    from datasets import load_dataset
    from transformers import HubertModel, Wav2Vec2FeatureExtractor

    dev = resolve_device("auto")
    print(f"[1/3] Extracting real HuBERT-base-ls960 embeddings on {dev} (all {num_clips} LibriSpeech clips)...")
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    ds = ds.cast_column("audio", ds.features["audio"].__class__(decode=False))

    feat_ext = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    hubert = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(dev)
    hubert.eval()

    raw_seqs: List[torch.Tensor] = []
    for i in range(min(num_clips, len(ds))):
        wav_np, sr = sf.read(io.BytesIO(ds[i]["audio"]["bytes"]), dtype="float32")
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=-1)
        if sr != 16000:
            ratio = 16000 / sr
            idx = np.linspace(0, len(wav_np) - 1, int(len(wav_np) * ratio))
            wav_np = np.interp(idx, np.arange(len(wav_np)), wav_np).astype(np.float32)
        inp = feat_ext(wav_np, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
        with torch.no_grad():
            hidden = hubert(inp).last_hidden_state.squeeze(0).cpu()
        if hidden.shape[0] >= seq_len:
            start = (hidden.shape[0] - seq_len) // 2
            raw_seqs.append(hidden[start : start + seq_len].contiguous())
        else:
            pad = torch.zeros(seq_len - hidden.shape[0], hidden.shape[1])
            raw_seqs.append(torch.cat([hidden, pad], dim=0).contiguous())

    del hubert
    if dev.type == "mps":
        torch.mps.empty_cache()

    # 75 / 25 split (strict train-only statistics)
    split = int(0.75 * len(raw_seqs))
    tr_raw = torch.stack(raw_seqs[:split], dim=0)
    te_raw = torch.stack(raw_seqs[split:], dim=0)

    flat_tr = tr_raw.reshape(-1, 768)
    mean = flat_tr.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(flat_tr - mean, full_matrices=False)
    proj = vh[:target_dim].T

    tr_proj = ((flat_tr - mean) @ proj).reshape(tr_raw.shape[0], seq_len, target_dim)
    te_proj = ((te_raw.reshape(-1, 768) - mean) @ proj).reshape(te_raw.shape[0], seq_len, target_dim)
    std = tr_proj.reshape(-1, target_dim).std(dim=0).clamp(min=1e-5)
    tr_proj = (tr_proj / std).contiguous()
    te_proj = (te_proj / std).contiguous()

    print(f"[2/3] Fitting K={codebook_k} semantic codebook on training split...")
    centroids = _fit_kmeans_torch(tr_proj.reshape(-1, target_dim), k=codebook_k, iters=15, seed=42)

    u = 5
    tr_batches = [tr_proj[i : i + u] for i in range(0, (tr_proj.shape[0] // u) * u, u)]
    te_batches = [te_proj[i : i + u] for i in range(0, (te_proj.shape[0] // u) * u, u)]
    print(f"      Ready: {len(tr_batches)} train batches, {len(te_batches)} test batches (U={u}, L={seq_len}, D={target_dim}).")
    return tr_batches, te_batches, centroids


def _unit_accuracy(x_true: torch.Tensor, x_hat: torch.Tensor, centroids: torch.Tensor) -> Tuple[float, float]:
    """Top-1 and Top-5 discrete semantic unit recovery accuracy against K=100 codebook."""
    ft = x_true.reshape(-1, x_true.shape[-1])
    fh = x_hat.reshape(-1, x_hat.shape[-1])
    true_ids = torch.cdist(ft, centroids).argmin(dim=-1)
    dists_hat = torch.cdist(fh, centroids)
    top5 = dists_hat.topk(5, dim=-1, largest=False).indices
    top1_acc = float((top5[:, 0] == true_ids).float().mean().item())
    top5_acc = float((top5 == true_ids.unsqueeze(-1)).any(dim=-1).float().mean().item())
    return top1_acc, top5_acc


def run_seed(
    jsc_type: str,
    train_batches: List[torch.Tensor],
    test_batches: List[torch.Tensor],
    centroids: torch.Tensor,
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
    cent_dev = centroids.to(device)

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

    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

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
            rx, _ = channel.transmit_uplink(enc(x), h_t, h_e, snr_db=train_snr)
            x_hat = dec(rx, seq_len=seq_len)
            loss = F.mse_loss(x_hat, x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()
        loss_curve.append(float(np.mean(ep_losses)))
    train_time_s = time.perf_counter() - t0

    enc.eval()
    dec.eval()
    sample_x = test_batches[0].to(device)
    with torch.no_grad():
        for _ in range(3):
            _ = dec(enc(sample_x), seq_len=seq_len)
        t_inf = time.perf_counter()
        for _ in range(25):
            _ = dec(enc(sample_x), seq_len=seq_len)
        infer_ms = ((time.perf_counter() - t_inf) / 25) * 1000.0

    snr_list = [0, 6, 12, 18, 24]
    mse_snr, cos_snr, top1_snr, top5_snr = [], [], [], []
    with torch.no_grad():
        for snr in snr_list:
            ms, cs, t1s, t5s = [], [], [], []
            for idx, batch in enumerate(test_batches):
                set_seed(1000 + snr * 31 + idx + seed)
                x = batch.to(device)
                h_t, h_e = channel.sample_channel(num_users, "rician", csi_error_var=0.1)
                rx, _ = channel.transmit_uplink(enc(x), h_t, h_e, snr_db=float(snr))
                x_hat = dec(rx, seq_len=seq_len)
                ms.append(float(F.mse_loss(x_hat, x).item()))
                cs.append(float(F.cosine_similarity(x_hat, x, dim=-1).mean().item()))
                a1, a5 = _unit_accuracy(x, x_hat, cent_dev)
                t1s.append(a1)
                t5s.append(a5)
            mse_snr.append(float(np.mean(ms)))
            cos_snr.append(float(np.mean(cs)))
            top1_snr.append(float(np.mean(t1s)))
            top5_snr.append(float(np.mean(t5s)))

    return {
        "params_total": params_total,
        "mflops_user": mflops_user,
        "train_time_s": train_time_s,
        "infer_ms": infer_ms,
        "loss_curve": loss_curve,
        "snr_db": snr_list,
        "mse_snr": mse_snr,
        "cos_snr": cos_snr,
        "top1_snr": top1_snr,
        "top5_snr": top5_snr,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2025])
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    tr_batches, te_batches, centroids = load_real_speech_with_codebook()
    jsc_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_label = (
        f"NVIDIA CUDA ({torch.cuda.get_device_name(0)})"
        if jsc_dev.type == "cuda"
        else "Apple M4 CPU (+ HuBERT on MPS)"
    )

    print(f"[3/3] Fair 6-architecture converged run ({args.epochs} epochs, CosineAnnealingLR, {len(args.seeds)} seeds)...")
    agg: Dict[str, Dict] = {}
    for key, label, _, _ in ARCHITECTURES:
        runs = [run_seed(key, tr_batches, te_batches, centroids, args.epochs, s, jsc_dev) for s in args.seeds]
        i18 = runs[0]["snr_db"].index(18)
        agg[key] = {
            "label": label,
            "params_total": runs[0]["params_total"],
            "mflops_user": round(runs[0]["mflops_user"], 2),
            "train_time_s_mean": round(float(np.mean([r["train_time_s"] for r in runs])), 2),
            "infer_ms_mean": round(float(np.mean([r["infer_ms"] for r in runs])), 2),
            "loss_curve_mean": np.mean([r["loss_curve"] for r in runs], axis=0).round(5).tolist(),
            "snr_db": runs[0]["snr_db"],
            "mse_snr_mean": np.mean([r["mse_snr"] for r in runs], axis=0).round(5).tolist(),
            "mse_snr_std": np.std([r["mse_snr"] for r in runs], axis=0).round(5).tolist(),
            "cos_snr_mean": np.mean([r["cos_snr"] for r in runs], axis=0).round(5).tolist(),
            "cos_snr_std": np.std([r["cos_snr"] for r in runs], axis=0).round(5).tolist(),
            "top1_snr_mean": np.mean([r["top1_snr"] for r in runs], axis=0).round(5).tolist(),
            "top1_snr_std": np.std([r["top1_snr"] for r in runs], axis=0).round(5).tolist(),
            "top5_snr_mean": np.mean([r["top5_snr"] for r in runs], axis=0).round(5).tolist(),
            "top5_snr_std": np.std([r["top5_snr"] for r in runs], axis=0).round(5).tolist(),
        }
        a = agg[key]
        print(
            f"  -> {label:18s} | params={a['params_total']:,} | MSE@18={a['mse_snr_mean'][i18]:.4f}±{a['mse_snr_std'][i18]:.4f} "
            f"| Cos={a['cos_snr_mean'][i18]:.4f} | UnitTop1={a['top1_snr_mean'][i18]*100:.1f}% "
            f"| UnitTop5={a['top5_snr_mean'][i18]*100:.1f}% | infer={a['infer_ms_mean']:.2f}ms"
        )

    # 4-panel publication plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))

    ax = axes[0, 0]
    for key, label, color, _ in ARCHITECTURES:
        ax.plot(range(1, args.epochs + 1), agg[key]["loss_curve_mean"], color=color, linewidth=2, label=label)
    ax.set_title(f"(a) Converged Training Loss ({args.epochs} epochs, Cosine LR)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Embedding MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper right")

    ax = axes[0, 1]
    for key, label, color, style in ARCHITECTURES:
        a = agg[key]
        ax.errorbar(a["snr_db"], a["mse_snr_mean"], yerr=a["mse_snr_std"], fmt=style, color=color, linewidth=2, capsize=3, label=label)
    ax.set_title("(b) Test MSE vs. SNR (Real Speech, 3 Seeds)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Test Embedding MSE (lower is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right", ncol=2, framealpha=0.95)

    ax = axes[1, 0]
    for key, label, color, style in ARCHITECTURES:
        a = agg[key]
        y = [v * 100.0 for v in a["top1_snr_mean"]]
        ye = [v * 100.0 for v in a["top1_snr_std"]]
        ax.errorbar(a["snr_db"], y, yerr=ye, fmt=style, color=color, linewidth=2, capsize=3, label=label)
    ax.set_title("(c) Downstream Unit Recovery Top-1 Accuracy (K=100 Codebook)")
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Top-1 Unit Accuracy (%) (higher is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower right", ncol=2, framealpha=0.95)

    ax = axes[1, 1]
    for key, label, color, _ in ARCHITECTURES:
        a = agg[key]
        i18 = a["snr_db"].index(18)
        size = max(90, (a["params_total"] / 1_000_000) * 320)
        ax.scatter(
            a["mflops_user"],
            a["top1_snr_mean"][i18] * 100.0,
            s=size,
            color=color,
            alpha=0.86,
            edgecolors="black",
            linewidths=0.9,
            label=f"{label} ({a['params_total']/1e3:.0f}k)",
        )
        dx, dy = (8, 5)
        if key == "lstm":
            dx, dy = -34, -15
        elif key == "transformer":
            dx, dy = -52, 8
        elif key == "tcn_attn":
            dx, dy = -48, 8
        ax.annotate(label.split()[0], (a["mflops_user"], a["top1_snr_mean"][i18] * 100.0), textcoords="offset points", xytext=(dx, dy), fontsize=8.3, fontweight="bold")
    ax.set_title("(d) Efficiency vs. Downstream Unit Accuracy (@ 18 dB)")
    ax.set_xlabel("Paper-Scale JSC Complexity (MFLOPs / User)")
    ax.set_ylabel("Top-1 Unit Accuracy (%) (higher is better)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left", framealpha=0.95)

    fig.suptitle(f"Fair Converged Real-Speech Benchmark (6 Architectures, {dev_label})", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "real_speech_fair_6arch.png", dpi=180)
    plt.close(fig)

    md_lines = [
        "# Fair 60-Epoch Converged Real-Speech Benchmark (6 JSC Architectures)",
        "",
        f"- **Dataset:** All 73 real English speech clips (`hf-internal-testing/librispeech_asr_dummy`, 75/25 split, train-only SVD 768→128 & K=100 codebook).",
        f"- **Training:** `{args.epochs}` epochs, `AdamW` + `CosineAnnealingLR`, **{len(args.seeds)} seeds** (`{args.seeds}`), `{dev_label}`.",
        "",
        "| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms) | Test MSE @ 18 dB ↓ | Cosine Sim @ 18 dB ↑ | Unit Top-1 @ 18 dB ↑ | Unit Top-5 @ 18 dB ↑ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label, _, _ in ARCHITECTURES:
        a = agg[key]
        i18 = a["snr_db"].index(18)
        md_lines.append(
            f"| **{label}** | {a['params_total']:,} | {a['mflops_user']:.2f} | {a['infer_ms_mean']:.2f} | "
            f"{a['mse_snr_mean'][i18]:.4f} ± {a['mse_snr_std'][i18]:.4f} | "
            f"{a['cos_snr_mean'][i18]:.4f} ± {a['cos_snr_std'][i18]:.4f} | "
            f"{a['top1_snr_mean'][i18]*100:.2f}% ± {a['top1_snr_std'][i18]*100:.2f}% | "
            f"{a['top5_snr_mean'][i18]*100:.2f}% ± {a['top5_snr_std'][i18]*100:.2f}% |"
        )
    md = "\n".join(md_lines) + "\n"
    (RESULTS_DIR / "real_speech_fair_6arch.md").write_text(md, encoding="utf-8")
    (RESULTS_DIR / "real_speech_fair_6arch.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
