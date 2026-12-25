# Real Speech Benchmark: Pretrained HuBERT-base-ls960 + mMIMO Rician Channel

- **Dataset:** `hf-internal-testing/librispeech_asr_dummy` (60 real English speech clips, 16 kHz, 75/25 train/test split, train-only SVD 768→128).
- **Encoder:** Pretrained `facebook/hubert-base-ls960` (detected functional linearity depth `d=0`, scores `[0.8485, 0.876, 0.8759, 0.8631, 0.8549, 0.848, 0.8557, 0.8721, 0.8799, 0.8767, 0.8338, 0.8944]`).
- **Compute:** `Local CPU (Apple M4) + HuBERT on MPS`, **3 seeds** (`[42, 123, 2025]`), `25` epochs, **full paper-scale JSC dimensions**.

| Architecture | Params (UL+DL) | MFLOPs / User | Infer (ms/batch) | Test MSE @ 18 dB | Cosine Sim @ 18 dB | Test MSE @ 0 dB | Test MSE @ $\sigma_e^2=0.5$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 12.75 | 0.6056 ± 0.0058 | 0.6106 ± 0.0061 | 0.6073 ± 0.0063 | 0.6706 ± 0.0091 |
| **GRU (Proposed Ext.)** | 764,960 | 174.59 | 9.35 | 0.4612 ± 0.0034 | 0.7270 ± 0.0029 | 0.4662 ± 0.0027 | 0.5445 ± 0.0121 |
| **TCN (Proposed Ext.)** | 341,952 | 77.86 | 2.05 | 0.3750 ± 0.0073 | 0.7854 ± 0.0040 | 0.3945 ± 0.0057 | 0.4948 ± 0.0128 |
| **Transformer** | 705,248 | 217.06 | 2.10 | 0.3024 ± 0.0064 | 0.8337 ± 0.0037 | 0.3317 ± 0.0062 | 0.4401 ± 0.0153 |
| **MLP** | 185,760 | 42.47 | 0.42 | 0.4895 ± 0.0049 | 0.7121 ± 0.0018 | 0.4974 ± 0.0065 | 0.6267 ± 0.0123 |
