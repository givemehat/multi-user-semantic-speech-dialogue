# Multi-User Semantic Communication for Interactive Speech Dialogue With Dynamic Resource Allocation

PyTorch implementation of:

> **Zhikai Liu and Tharmalingam Ratnarajah**, *"Multi-User Semantic Communication for Interactive Speech Dialogue With Dynamic Resource Allocation,"* **IEEE Transactions on Network Science and Engineering (TNSE)**, Vol. 12, No. 5, pp. 3901–3918, Sept./Oct. 2025. DOI: `10.1109/TNSE.2025.3566336`.

---

## Architecture Overview

This repository implements every component, equation, and training stage of the paper in modular PyTorch:

```text
User Side (u = 1..U)                         BS Side (W = 64 antennas)
─────────────────────────────────────────    ──────────────────────────────────────
Speech Spectrum s_{u,t} = {b, q}             Y_t = H^UL X_t + N_t      (Eq. 11)
  └─ HuBERT-base + Hybrid Token Fusion       └─ L-MMSE Receiver        (Eq. 12-14)
       ├─ BSM temporal window matching       └─ UL LSTM JSC Decoder    (Eq. 16)
       ├─ Pruning (layers l < d)             └─ Shared Embedding E     (Sec. III-E)
       ├─ MLERP merging (layers l >= d)      └─ Unit-LongT5-TQA Gen.   (Eq. 17)
       └─ Functional Linearity (Eq. 3-4)     └─ DL LSTM JSC Encoder    (Eq. 18)
  └─ Distributed Memory M_{u,t} (Eq. 5)      └─ RZF Precoder           (Eq. 20)
  └─ KD Speech Context Retrieval (Eq. 6-9)      + REDQ Resource Alloc. (Alg. 2)
  └─ UL LSTM JSC Encoder (Eq. 10)
             │                                          │
             ▼  (Uplink mMIMO)                          ▼  (Downlink mMIMO)
User Side RX: DL LSTM JSC Decoder (Eq. 21) -> HiFi-GAN Vocoder (Eq. 22) -> a_hat_{u,t}
```

### Dual Execution Modes

1. **Fast Simulation Mode (default, runs locally on CPU / Apple Silicon M4):**
   Self-contained PyTorch implementation of every module (12-layer HuBERT-style Transformer with Token Fusion + K-means quantizer, Bi-sentence CNN+Transformer retriever with KD NLL loss, seq2seq Unit QA, HiFi-GAN-style vocoder proxy, UL/DL LSTM/Transformer/MLP JSC codecs, mMIMO Rayleigh/Rician/AWGN channels with imperfect CSI, L-MMSE/RZF/SVD precoding, and REDQ/SAC/TD3/DDPG RL agents).
2. **Pretrained HuggingFace Hooks (`requirements-pretrained.txt`):**
   Optional wrappers (`PretrainedHuBERTEncoder` with `patch_hubert_with_token_fusion`, `PretrainedLongT5QA`, and `SpokenNarrativeQADataset`) for scaling to full `facebook/hubert-base-ls960`, `roberta-base`, `google/long-t5-tglobal-base`, and real Spoken-NarrativeQA audio on GPU.

---

## Repository Structure

```text
.
├── src/
│   ├── config.py               # Exact paper hyperparameters (paper_config) & fast_sim_config
│   ├── semantic/
│   │   ├── token_fusion.py     # BSM, Pruning, MLERP (Eq. 2), Functional Linearity (Eq. 3-4), HF patcher
│   │   ├── encoder.py          # HuBERT+TF quantizer + periodic K-means + PretrainedHuBERTEncoder
│   │   ├── memory.py           # Per-user FIFO queue M_{u,t} (Eq. 5) + SharedExpandingEmbedding E
│   │   ├── retrieval.py        # KD-SCR bi-encoder (Eq. 6-9, 23-24) + RawDotProduct ablation
│   │   ├── qa_model.py         # UnitQAGenerator (Eq. 17) + PretrainedLongT5QA wrapper
│   │   └── vocoder.py          # UnitVocoder HiFi-GAN proxy (Eq. 22, 25)
│   ├── channel/
│   │   └── mimo.py             # AWGN/Rayleigh/Rician, imperfect CSI, L-MMSE (Eq. 12), RZF (Eq. 20), SVD
│   ├── jsc/
│   │   └── codecs.py           # LSTM (proposed), Transformer, and MLP UL/DL JSC codecs
│   ├── rl/
│   │   ├── env.py              # MDP environment, bandwidth/power constraints, reward (Eq. 29-30)
│   │   └── agents.py           # REDQ (Alg. 2, Eq. 31-35), SAC, TD3, and DDPG agents
│   ├── baselines/
│   │   └── systems.py          # All 10 ablation & benchmark variant configs (Sec. VI-A-4)
│   ├── data/
│   │   └── dataset.py          # Synthetic multi-turn (0%->90% unrelated ramp) + Spoken-NarrativeQA loader
│   ├── training/
│   │   └── trainer.py          # MultiUserSemanticSystem + FourStepTrainer (Algorithm 1 & 2)
│   └── utils/
│       ├── device.py           # CUDA / Apple MPS / CPU device helper & seeding
│       └── metrics.py          # Exact ROUGE-L, FLOPs estimator, compression ratio, effective duration
├── scripts/
│   ├── smoke_test.py           # Fast end-to-end verification of Algorithm 1 & Algorithm 2
│   ├── run_experiments.py      # Generates Figs. 2-11, results/summary.json, results/complexity_table.md
│   └── run_pretrained_demo.py  # Optional HuggingFace pretrained pipeline test
├── tests/
│   └── test_components.py      # Unit tests for all paper operators & modules
├── results/                    # Generated figures and summaries (after running run_experiments.py)
├── .github/workflows/ci.yml    # GitHub Actions CI (pytest + smoke test)
├── pyproject.toml
├── requirements.txt
└── requirements-pretrained.txt
```

---

## Quick Start

### 1. Install Dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional, for real HuggingFace weights and audio datasets)*:

```bash
pip install -r requirements-pretrained.txt
```

### 2. Run Unit Tests

```bash
pytest -v
```

### 3. Run End-to-End Smoke Test (Algorithm 1 + Algorithm 2)

```bash
python -m scripts.smoke_test
```

### 4. Reproduce Simulation Experiments & Plots

```bash
python -m scripts.run_experiments
```

Outputs are written to `results/figures/` and `results/summary.json` / `results/complexity_table.md`.

### 5. Pretrained HuggingFace Hook Demo (Optional)

```bash
python -m scripts.run_pretrained_demo --test-qa
```

---

## Implementation Notes & Paper Details

- **Hyperparameters (`src/config.py`)**: `paper_config()` mirrors Section VI-A verbatim (`W=64`, `U=5`, `M=10`, `K=100`, `C=768`, `N_R=60`, `d=3`, `tau_d=0.7`, `G=10`, `L_max=4096`, `xi_1=xi_2=0.5`, `B_tot=20 MHz`, `P_S=20 dBm`, `delta_s=32`, `alpha=3`, `zeta_r=2`, `sigma_e^2=0.1`, `beta=2e-4`, `lambda_n=1.0`, `J=10`, `|F|=3`, `rho=0.005`, `gamma=0.95`).
- **BS Transmit Power (`P_BS`)**: Section VI-A of the paper prints `PBS = 100 dBm` (which equals 10 MW in linear Watts and is likely a unit typo for ~40–50 dBm, i.e., 10–100 W). `ChannelConfig.bs_power_dbm` preserves the exact reported value `100.0`, while `MassiveMIMOChannel.effective_bs_power_w` caps the effective link-budget power at `100 W` (50 dBm) so SNR sweeps remain physically meaningful.
- **Rician Channel Normalization**: Uses `mu = sqrt(zeta_r / (zeta_r + 1))` and `sigma = sqrt(1 / (zeta_r + 1))` so average channel gain satisfies `E[|h|^2] = 1`.
- **Apple Silicon (MPS) Compatibility**: Complex-valued linear algebra (`L-MMSE`, `RZF`, `SVD`) runs in `complex128` on CPU for guaranteed numerical precision and cross-platform compatibility.
- **Generated vs. Paper Figures**: The plots in `results/figures/` are **computed directly by this codebase** in fast simulation mode; full Spoken-NarrativeQA ROUGE-L replication requires downloading the dataset and training the full-scale HuggingFace checkpoints on GPU.

---

## Generated Simulation Results

All results below are computed directly by `python -m scripts.run_experiments` (see [`results/summary.json`](results/summary.json) and [`results/complexity_table.md`](results/complexity_table.md)):

| System | JSC Trainable Params | JSC MFLOPs / User | Effective Duration (s) | Sample UL Symbols | Symbol Savings vs. Trad. (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proposed (LSTM JSC + TF) | 1,002,784 | 228.85 | 131.9 | 4,096 | 99.57% |
| Proposed w/ TR JSC | 705,248 | 217.06 | 131.9 | 4,096 | 99.57% |
| Proposed w/ MLP JSC | 185,760 | 42.47 | 131.9 | 4,096 | 99.57% |
| Proposed w/o TF (LSTM JSC) | 1,002,784 | 343.28 | 81.9 | 6,400 | 98.88% |

Generated figures saved in `results/figures/`:
- `fig2_parameter_analysis.png` — Token reduction `N_R` sweep (peaks at `N_R=60`), layer functional linearity `FL_avg(f_l)`, penalty `lambda_n` sweep (peaks at `lambda_n=1.0`)
- `fig3_complexity_vs_users.png` — Analytical JSC GFLOPs vs. user count (`LSTM` / `Transformer` / `MLP`)
- `fig4_rl_reward_comparison.png` — RL reward convergence (`REDQ` vs. `SAC` vs. `TD3` vs. `DDPG`)
- `fig5_accuracy_vs_timeslot.png` — Answer ROUGE-L across time slots `t=1..10`
- `fig6_sinr_vs_csi_error.png` — Post-MMSE UL SINR vs. CSI estimation error variance `sigma_e^2`
- `fig7_context_vs_memory.png` — Historical context retention vs. memory queue capacity `M`
- `fig8_fig10_users_sweep.png` — SINR & end-to-end latency vs. user count (`AWGN` / `Rician` / `Rayleigh`)
- `fig9_fig11_snr_sweep.png` — SINR & end-to-end latency vs. SNR (`AWGN` / `Rician` / `Rayleigh`)

![Parameter Analysis](results/figures/fig2_parameter_analysis.png)
![RL Reward Comparison](results/figures/fig4_rl_reward_comparison.png)
![User Sweep](results/figures/fig8_fig10_users_sweep.png)

---

## Extension: GRU & TCN JSC Codecs (Head-to-Head Comparison)

Beyond replicating the paper's BiLSTM, Transformer, and MLP JSC codecs, this repository adds **bidirectional GRU** (`--jsc gru`) and **dilated residual TCN** (`--jsc tcn`) JSC codecs ([`src/jsc/codecs.py`](src/jsc/codecs.py)) to evaluate lighter, faster, and parallelizable alternatives.

Run the controlled 5-way benchmark locally (or on an NVIDIA GPU via `scripts/train_ngc.sh` / `docker/Dockerfile.ngc`):

```bash
python -m scripts.compare_jsc_codecs --epochs 25 --train-batches 24 --eval-batches 10 --seq-len 48
```

| Architecture | Paper-Scale Params (UL+DL) | Paper MFLOPs / User | Train Time (s) | Infer Latency (ms/batch) | Final Train MSE | Test MSE @ 18 dB | Test MSE @ 0 dB | Test MSE @ $\sigma_e^2=0.5$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 9.30 | 4.62 | 0.65559 | 0.72145 | 0.72739 | 0.79021 |
| **GRU (Proposed Ext.)** | 764,960 | 174.59 | 12.35 | 2.54 | 0.60304 | 0.62021 | 0.62910 | 0.71455 |
| **TCN (Proposed Ext.)** | **341,952** | **77.86** | **2.50** | **0.98** | 0.47958 | **0.56538** | **0.59029** | **0.68191** |
| **Transformer** | 705,248 | 217.06 | 3.31 | 0.72 | **0.45200** | 0.59967 | 0.62335 | 0.72663 |
| **MLP** | 185,760 | 42.47 | 1.15 | 0.13 | 0.73073 | 0.74027 | 0.74819 | 0.82716 |

- **TCN vs. LSTM:** `65.9%` fewer params, `66.0%` fewer FLOPs, `4.70x` faster inference, and **21.6% lower Test MSE at 18 dB** (`0.56538` vs `0.72145`).
- **GRU vs. LSTM:** `23.7%` fewer params, `23.7%` fewer FLOPs, `1.81x` faster inference, and **14.0% lower Test MSE at 18 dB** (`0.62021` vs `0.72145`).

![JSC Architecture Comparison](results/figures/jsc_architecture_comparison.png)

### Real Human Speech Benchmark (`LibriSpeech` + Pretrained `facebook/hubert-base-ls960`, 3 Seeds)

Real 16 kHz English speech clips (`hf-internal-testing/librispeech_asr_dummy`, 60 clips, 75/25 split, train-only SVD `768 -> 128`) encoded with pretrained `facebook/hubert-base-ls960` on Apple M4 MPS, transmitted through the full paper-scale mMIMO Rician channel across **3 seeds** (`[42, 123, 2025]`):

| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms/batch) | Test MSE @ 18 dB ↓ | Cosine Sim @ 18 dB ↑ | Test MSE @ 0 dB ↓ | Test MSE @ $\sigma_e^2=0.5$ ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 12.75 | 0.6056 ± 0.0058 | 0.6106 ± 0.0061 | 0.6073 ± 0.0063 | 0.6706 ± 0.0091 |
| **GRU (Proposed Ext.)** | 764,960 | 174.59 | 9.35 | 0.4612 ± 0.0034 | 0.7270 ± 0.0029 | 0.4662 ± 0.0027 | 0.5445 ± 0.0121 |
| **TCN (Proposed Ext.)** | **341,952** | **77.86** | **2.05** | 0.3750 ± 0.0073 | 0.7854 ± 0.0040 | 0.3945 ± 0.0057 | 0.4948 ± 0.0128 |
| **Transformer** | 705,248 | 217.06 | 2.10 | **0.3024 ± 0.0064** | **0.8337 ± 0.0037** | **0.3317 ± 0.0062** | **0.4401 ± 0.0153** |
| **MLP** | 185,760 | 42.47 | 0.42 | 0.4895 ± 0.0049 | 0.7121 ± 0.0018 | 0.4974 ± 0.0065 | 0.6267 ± 0.0123 |

- **TCN** hits the best efficiency–accuracy Pareto point on real speech: `65.9%` fewer params & `66.0%` fewer FLOPs than LSTM, `6.2x` faster inference (`2.05 ms` vs `12.75 ms`), `38.1%` lower MSE, and `+0.1748` higher cosine similarity.
- **GRU** beats LSTM across every metric: `23.7%` fewer params/FLOPs, `1.36x` faster inference, `23.8%` lower MSE, and `+0.1164` higher cosine similarity.
- **Transformer** achieves the lowest absolute MSE (`0.3024`) and highest cosine similarity (`0.8337`) on real speech, at `2.06x` the parameters and `2.79x` the FLOPs of TCN.

![Real Speech JSC Comparison](results/figures/real_speech_jsc_comparison.png)
![Real HuBERT Functional Linearity](results/figures/real_hubert_linearity.png)

### Fair 60-Epoch Converged Real-Speech Benchmark (6 Architectures + Downstream Unit Accuracy)

All 6 paper-scale JSC codecs (`LSTM`, `GRU`, `TCN`, **`TCN-Attn Hybrid`**, `Transformer`, `MLP`) trained to full convergence (`60` epochs, `AdamW` + `CosineAnnealingLR`, `3` seeds) on **all 73 real LibriSpeech clips** (`facebook/hubert-base-ls960`, train-only SVD `768 -> 128` and train-only `K=100` K-means codebook matching HuBERT-base-100):

| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms) | Test MSE @ 18 dB ↓ | Cosine Sim @ 18 dB ↑ | Unit Top-1 @ 18 dB ↑ | Unit Top-5 @ 18 dB ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 13.07 | 0.5132 ± 0.0065 | 0.6879 ± 0.0044 | 72.31% ± 0.92% | 94.65% ± 0.15% |
| **GRU** | 764,960 | 174.59 | 10.38 | 0.3828 ± 0.0031 | 0.7821 ± 0.0021 | 80.05% ± 0.48% | 97.80% ± 0.14% |
| **TCN** | **341,952** | **77.86** | 2.23 | 0.2933 ± 0.0014 | 0.8368 ± 0.0008 | 84.91% ± 0.77% | 98.47% ± 0.34% |
| **TCN-Attn (Hybrid)** | 549,920 | 145.10 | 2.93 | 0.2315 ± 0.0044 | 0.8751 ± 0.0024 | 88.84% ± 0.51% | 99.35% ± 0.29% |
| **Transformer** | 705,248 | 217.06 | 1.89 | **0.2256 ± 0.0019** | **0.8790 ± 0.0013** | **89.84% ± 0.68%** | **99.42% ± 0.23%** |
| **MLP** | 185,760 | 42.47 | **0.39** | 0.4382 ± 0.0025 | 0.7520 ± 0.0021 | 82.38% ± 0.85% | 96.83% ± 0.31% |

- **TCN-Attn (Hybrid)** nearly matches the full Transformer (`88.84%` vs `89.84%` Top-1, `99.35%` vs `99.42%` Top-5) with **22.0% fewer params** and **33.2% fewer FLOPs** than Transformer — and **45.2% fewer params / 36.6% fewer FLOPs / 4.5× faster / +16.53 pp Top-1** than the paper’s BiLSTM!
- **Pure TCN** dominates the ultra-lightweight edge regime: **65.9% fewer params**, **66.0% fewer FLOPs**, **5.9× faster**, and **+12.60 pp Top-1** over LSTM.
- **GRU** cleanly outperforms LSTM (**23.7% lighter**, **+7.74 pp Top-1**).

![Fair 6-Architecture Real-Speech Benchmark](results/figures/real_speech_fair_6arch.png)

### Running Full-Scale Training on NVIDIA GPU (NGC / Colab / Kaggle)

- **One-click notebook:** [`notebooks/run_on_nvidia_gpu.ipynb`](notebooks/run_on_nvidia_gpu.ipynb) (works on Kaggle T4 or Google Colab T4/L4/A100).
- **NGC Docker container:**

```bash
export NGC_API_KEY=<your-ngc-api-key>
bash scripts/train_ngc.sh
```

---

## Citation

```bibtex
@article{liu2025multiuser,
  author  = {Liu, Zhikai and Ratnarajah, Tharmalingam},
  title   = {Multi-User Semantic Communication for Interactive Speech Dialogue With Dynamic Resource Allocation},
  journal = {IEEE Transactions on Network Science and Engineering},
  volume  = {12},
  number  = {5},
  pages   = {3901--3918},
  year    = {2025},
  doi     = {10.1109/TNSE.2025.3566336}
}
```

## License

MIT — see [LICENSE](LICENSE).
