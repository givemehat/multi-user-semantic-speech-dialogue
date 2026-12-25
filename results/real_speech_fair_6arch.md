# Fair 60-Epoch Converged Real-Speech Benchmark (6 JSC Architectures)

- **Dataset:** All 73 real English speech clips (`hf-internal-testing/librispeech_asr_dummy`, 75/25 split, train-only SVD 768→128 & K=100 codebook).
- **Training:** `60` epochs, `AdamW` + `CosineAnnealingLR`, **3 seeds** (`[42, 123, 2025]`), `Apple M4 CPU (+ HuBERT on MPS)`.

| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms) | Test MSE @ 18 dB ↓ | Cosine Sim @ 18 dB ↑ | Unit Top-1 @ 18 dB ↑ | Unit Top-5 @ 18 dB ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 13.07 | 0.5132 ± 0.0065 | 0.6879 ± 0.0044 | 72.31% ± 0.92% | 94.65% ± 0.15% |
| **GRU** | 764,960 | 174.59 | 10.38 | 0.3828 ± 0.0031 | 0.7821 ± 0.0021 | 80.05% ± 0.48% | 97.80% ± 0.14% |
| **TCN** | 341,952 | 77.86 | 2.23 | 0.2933 ± 0.0014 | 0.8368 ± 0.0008 | 84.91% ± 0.77% | 98.47% ± 0.34% |
| **TCN-Attn (Hybrid)** | 549,920 | 145.10 | 2.93 | 0.2315 ± 0.0044 | 0.8751 ± 0.0024 | 88.84% ± 0.51% | 99.35% ± 0.29% |
| **Transformer** | 705,248 | 217.06 | 1.89 | 0.2256 ± 0.0019 | 0.8790 ± 0.0013 | 89.84% ± 0.68% | 99.42% ± 0.23% |
| **MLP** | 185,760 | 42.47 | 0.39 | 0.4382 ± 0.0025 | 0.7520 ± 0.0021 | 82.38% ± 0.85% | 96.83% ± 0.31% |
