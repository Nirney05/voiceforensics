# VoiceForensics results: ASVspoof 2019 LA

Split `official/official`, 71,237 test clips. Seeds: [1, 2, 3] for neural models, 1 for logistic regression and the augmented LCNN. Thresholds, calibration and abstention bands were fixed on dev.
Primary model, chosen by mean dev EER before any test access: **Fusion (concat)**.

## Test results

| model | seeds | eer | auc | f1 | ece | coverage | selective_risk |
|---|---|---|---|---|---|---|---|
| Logistic regression (LFCC) | 1 | 28.39 (1 run) | 0.79 (1 run) | 0.74 (1 run) | 0.37 (1 run) | 77.50 (1 run) | 6.14 (1 run) |
| LFCC-LCNN | 3 | 17.68 ± 1.54 [13.86, 21.49] | 0.91 ± 0.01 [0.87, 0.94] | 0.82 ± 0.03 [0.75, 0.90] | 0.27 ± 0.04 [0.17, 0.38] | 94.82 ± 5.26 [81.74, 100.00] | 6.54 ± 1.53 [2.74, 10.33] |
| LFCC-LCNN + augmentation | 1 | 18.06 (1 run) | 0.91 (1 run) | 0.75 (1 run) | 0.21 (1 run) | 99.69 (1 run) | 10.11 (1 run) |
| WavLM frozen + MLP | 3 | 7.19 ± 0.77 [5.27, 9.11] | 0.98 ± 0.00 [0.97, 0.99] | 0.89 ± 0.00 [0.88, 0.90] | 0.08 ± 0.01 [0.04, 0.11] | 100.00 ± 0.00 [100.00, 100.00] | 7.58 ± 1.06 [4.95, 10.21] |
| Fusion (concat) | 3 | 6.48 ± 0.34 [5.63, 7.34] | 0.98 ± 0.00 [0.98, 0.99] | 0.90 ± 0.01 [0.88, 0.92] | 0.09 ± 0.03 [0.03, 0.15] | 100.00 ± 0.00 [100.00, 100.00] | 8.93 ± 1.90 [4.22, 13.65] |

EER, coverage and selective risk in %. Mean ± std [95% t-CI] over seeds.

## EER by attack (%)

| attack | family | in train/dev | Logistic regression (LFCC) | LFCC-LCNN | LFCC-LCNN + augmentation | WavLM frozen + MLP | Fusion (concat) |
|---|---|---|---|---|---|---|---|
| A07 | source_filter_vocoder | no | 21.22 | 14.62 | 19.86 | 5.83 | 4.17 |
| A08 | neural_waveform | no | 16.11 | 7.17 | 4.46 | 1.34 | 1.28 |
| A09 | source_filter_vocoder | no | 6.7 | 4.68 | 3.01 | 0.89 | 0.55 |
| A10 | neural_waveform | no | 30.25 | 23.08 | 29.25 | 27.77 | 23.95 |
| A11 | spectral_inversion | no | 9.15 | 8.73 | 9.24 | 7.74 | 5.74 |
| A12 | neural_waveform | no | 46.76 | 33.37 | 28.58 | 6.17 | 6.48 |
| A13 | waveform_filtering | no | 39.28 | 21 | 15.27 | 0.38 | 0.22 |
| A14 | source_filter_vocoder | no | 38.28 | 21.93 | 21.23 | 1.07 | 1.03 |
| A15 | neural_waveform | no | 26.44 | 23.98 | 18.97 | 9.88 | 10.39 |
| A16 | waveform_concatenation | no | 28.84 | 14.28 | 12.92 | 3.05 | 2.06 |
| A17 | waveform_filtering | no | 31.77 | 15.48 | 13.63 | 0.38 | 0.46 |
| A18 | source_filter_vocoder | no | 33.31 | 13.95 | 24.91 | 0.6 | 0.4 |
| A19 | spectral_filtering | no | 21.55 | 9.45 | 7.37 | 1.96 | 1.29 |

Each attack against all genuine test clips, averaged over seeds.

## Fusion against the better single branch

| seed | fusion vs | delta_eer | ci_lo | ci_hi | p_bootstrap |
|---|---|---|---|---|---|
| 1 | WavLM frozen + MLP | -0.002 | -0.0066 | 0.004 | 0.56 |
| 2 | WavLM frozen + MLP | -0.0122 | -0.0201 | -0.0061 | 0.0 |
| 3 | WavLM frozen + MLP | -0.007 | -0.0118 | -0.002 | 0.0 |

A negative delta favours fusion.

## Robustness (EER %)

| condition | LFCC-LCNN | LFCC-LCNN + augmentation | WavLM frozen + MLP | Fusion (concat) |
|---|---|---|---|---|
| clean - | 16.02 | 16.5 | 6.63 | 6.8 |
| noise_white 20dB | 50.97 | 23.79 | 8.74 | 9.87 |
| noise_white 10dB | 53.88 | 25.92 | 15.05 | 14.56 |
| noise_white 0dB | 63.21 | 27.42 | 24.76 | 21.96 |
| noise_pink 20dB | 36.9 | 24.53 | 7.8 | 9.22 |
| noise_pink 10dB | 57.36 | 27.48 | 12.21 | 13.11 |
| noise_pink 0dB | 59.03 | 32.04 | 25.75 | 25.73 |
| mp3 128kbps | 43.65 | 25.73 | 6.35 | 8.64 |
| mp3 64kbps | 43.2 | 26.53 | 7.41 | 9.22 |
| mp3 32kbps | 46.12 | 27.67 | 8.74 | 8.81 |
| telephone mulaw | 30.1 | 23.3 | 9.36 | 10.26 |
| telephone alaw | 29.6 | 23.19 | 8.97 | 10.68 |
| reverb rt60=0.3s | 25.73 | 26.21 | 29.61 | 22.33 |
| reverb rt60=0.6s | 27.2 | 27.87 | 38.29 | 29.04 |
| reverb rt60=0.9s | 31.72 | 29.13 | 39.81 | 34.47 |
| resample_chain 8000 | 25.47 | 24.8 | 6.31 | 6.69 |
| resample_chain 22050 | 40.29 | 24.27 | 6.8 | 8.75 |
| resample_chain 11025->44100 | 26.03 | 22.46 | 6.31 | 6.8 |

Seed 1, fixed stratified subset of 2,000 test clips. Compare conditions with `clean` in this table, not with the full test results. Intervals are in `robustness.csv`.
