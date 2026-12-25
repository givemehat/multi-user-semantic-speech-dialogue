# JSC Codec Complexity Summary (Paper-Scale Config, $U=5$)

| System | JSC Trainable Params | JSC MFLOPs / User | Effective Duration (s) | Sample UL Symbols | Symbol Savings vs. Trad. (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proposed (LSTM JSC + TF) | 1,002,784 | 228.85 | 131.9 | 4,096 | 99.57% |
| Proposed w/ TR JSC | 705,248 | 217.06 | 131.9 | 4,096 | 99.57% |
| Proposed w/ MLP JSC | 185,760 | 42.47 | 131.9 | 4,096 | 99.57% |
| Proposed w/o TF (LSTM JSC) | 1,002,784 | 343.28 | 81.9 | 6,400 | 98.88% |
