# JSC Codec Head-to-Head Comparison: LSTM vs. GRU vs. TCN vs. Transformer vs. MLP

- **Compute Backend:** `CPU`
- **Channel:** Multi-user Massive MIMO ($W=64, U=5$), Rician fading ($\zeta_r=2$), imperfect CSI ($\sigma_e^2=0.1$), L-MMSE uplink reception.

| Architecture | Paper-Scale Params (UL+DL) | Paper MFLOPs / User | Train Time (s) | Infer Latency (ms/batch) | Final Train MSE | Test MSE @ 18 dB | Test MSE @ 0 dB | Test MSE @ $\sigma_e^2=0.5$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LSTM (Paper)** | 1,002,784 | 228.85 | 9.30 | 4.62 | 0.65559 | 0.72145 | 0.72739 | 0.79021 |
| **GRU (Proposed Ext.)** | 764,960 | 174.59 | 12.35 | 2.54 | 0.60304 | 0.62021 | 0.62910 | 0.71455 |
| **TCN (Proposed Ext.)** | 341,952 | 77.86 | 2.50 | 0.98 | 0.47958 | 0.56538 | 0.59029 | 0.68191 |
| **Transformer** | 705,248 | 217.06 | 3.31 | 0.72 | 0.45200 | 0.59967 | 0.62335 | 0.72663 |
| **MLP** | 185,760 | 42.47 | 1.15 | 0.13 | 0.73073 | 0.74027 | 0.74819 | 0.82716 |

## Relative Savings vs. Paper's BiLSTM Baseline

- **GRU:** `+23.7%` params saved, `+23.7%` FLOPs saved, `1.81x` inference speed vs. LSTM.
- **TCN:** `+65.9%` params saved, `+66.0%` FLOPs saved, `4.70x` inference speed vs. LSTM.
- **TRANSFORMER:** `+29.7%` params saved, `+5.2%` FLOPs saved, `6.43x` inference speed vs. LSTM.
- **MLP:** `+81.5%` params saved, `+81.4%` FLOPs saved, `35.50x` inference speed vs. LSTM.
