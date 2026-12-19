# LFCC-LCNN reproduction: what matches and what deviates

Reference: ASVspoof 2021 baseline B3 (summary paper, arXiv 2109.00537, Sec. 4.2) built on the LCNN of
Lavrentyeva et al. (STC, Interspeech 2019). Implementation: `src/vf/models/lcnn.py`, config `configs/models/lcnn.yaml`.

| Aspect | Reference (verified unless noted) | This repo | Status |
|---|---|---|---|
| Front end | LFCC, 20 ms frame, 10 ms shift | LFCC 20 ms / 10 ms, Hamming, 512-point FFT | match |
| Coefficients | 19 static + energy, + delta + delta-delta (stated for the GMM baselines; LCNN "similar") | 20 static incl. c0 (energy proxy) + delta + delta-delta = 60 | close; c0 is not frame log-energy |
| Filterbank | 70 linear filters for the GMM baseline; LCNN value not stated in the summary | 20 linear filters | **deviation to verify** against the NII code |
| Log | natural log of filterbank energies | `log_lf=True` (torchaudio default is dB) | match |
| Back end | LCNN with MFM, BLSTM layers, average pooling over time | 9 conv layers with MFM, 4 max-pools, BN without affine, 2 residual BLSTM, mean pooling | layer widths recalled, **verify** |
| Dropout | (not stated) | 0.7 before BLSTM | recalled |
| Output / loss | (not stated in summary) | 2-class linear head + cross-entropy | deviation: kept identical across all models for comparability |
| Input length | full utterance (variable) | 4 s windows (1 s overlap), clip score = mean window logit | **deviation**: protocol-wide segmentation |
| Training data | LA 2019 train only, dev for selection, no augmentation | same on the official profile | match |
| Seeds | multiple runs recommended (Wang & Yamagishi 2021) | 5 seeds official, 3 toy | match |

Before quoting LCNN numbers as a faithful reproduction, diff the layer table against the reference code
(BSD-licensed NII repository) and either fix the deviations or keep them listed here.
