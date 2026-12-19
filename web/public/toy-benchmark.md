# VoiceForensics headline results (toy)

> **TOY SMOKE DATA - procedurally generated, no human speech. These numbers test the pipeline; they are NOT detection results and must not be quoted as such.**

All numbers measured by `vf` on the named split; mean ± std [95% t-CI] over seeds. Seeds: [1, 2, 3]. Split: `speaker/default` (hash `0557af25c277`).
Class convention: synthetic = positive; thresholds, temperature and abstention bands fixed on validation.

## 1. Baselines (test, core TTS/VC attacks)

| model | seeds | eer | auc | f1 | ece | coverage | selective_risk | params | cpu_ms_end_to_end |
|---|---|---|---|---|---|---|---|---|---|
| LR (MFCC) | 3 | 12.50 ± 0.00 [12.50, 12.50] | 0.88 ± 0.00 [0.88, 0.88] | 0.87 ± 0.00 [0.87, 0.87] | 0.18 ± 0.00 [0.18, 0.18] | 59.38 ± 0.00 [59.38, 59.38] | 10.53 ± 0.00 [10.53, 10.53] | 121 | 2.17 |
| RF (MFCC) | 3 | 22.92 ± 3.61 [13.95, 31.88] | 0.84 ± 0.01 [0.82, 0.86] | 0.83 ± 0.00 [0.83, 0.83] | 0.15 ± 0.02 [0.11, 0.19] | 30.21 ± 1.80 [25.73, 34.69] | 0.00 ± 0.00 [0.00, 0.00] | 7,900 | 46.66 |
| SVM (MFCC) | 3 | 18.75 ± 0.00 [18.75, 18.75] | 0.95 ± 0.00 [0.95, 0.95] | 0.81 ± 0.00 [0.81, 0.81] | 0.14 ± 0.00 [0.14, 0.14] | 53.12 ± 0.00 [53.12, 53.12] | 5.88 ± 0.00 [5.88, 5.88] | 19,481 | 2.55 |
| LR (LFCC) | 3 | 31.25 ± 0.00 [31.25, 31.25] | 0.78 ± 0.00 [0.78, 0.78] | 0.67 ± 0.00 [0.67, 0.67] | 0.20 ± 0.00 [0.20, 0.20] | 21.88 ± 0.00 [21.88, 21.88] | 0.00 ± 0.00 [0.00, 0.00] | 121 | 2.28 |
| RF (LFCC) | 3 | 27.08 ± 3.61 [18.12, 36.05] | 0.87 ± 0.01 [0.83, 0.91] | 0.78 ± 0.02 [0.73, 0.83] | 0.15 ± 0.02 [0.11, 0.19] | 29.17 ± 1.80 [24.68, 33.65] | 0.00 ± 0.00 [0.00, 0.00] | 8,416 | 36.54 |
| SVM (LFCC) | 3 | 43.75 ± 0.00 [43.75, 43.75] | 0.68 ± 0.00 [0.68, 0.68] | 0.58 ± 0.00 [0.58, 0.58] | 0.21 ± 0.00 [0.21, 0.21] | 68.75 ± 0.00 [68.75, 68.75] | 40.91 ± 0.00 [40.91, 40.91] | 25,894 | 2.52 |
| LR (CQCC) | 3 | 25.00 ± 0.00 [25.00, 25.00] | 0.79 ± 0.00 [0.79, 0.79] | 0.73 ± 0.00 [0.73, 0.73] | 0.22 ± 0.00 [0.22, 0.22] | 37.50 ± 0.00 [37.50, 37.50] | 16.67 ± 0.00 [16.67, 16.67] | 121 | 125.7 |
| RF (CQCC) | 3 | 27.08 ± 3.61 [18.12, 36.05] | 0.80 ± 0.02 [0.75, 0.84] | 0.68 ± 0.01 [0.65, 0.71] | 0.18 ± 0.03 [0.10, 0.27] | 30.21 ± 1.80 [25.73, 34.69] | 20.74 ± 1.28 [17.55, 23.93] | 10,584 | 150.87 |
| SVM (CQCC) | 3 | 18.75 ± 0.00 [18.75, 18.75] | 0.91 ± 0.00 [0.91, 0.91] | 0.78 ± 0.00 [0.78, 0.78] | 0.18 ± 0.00 [0.18, 0.18] | 56.25 ± 0.00 [56.25, 56.25] | 27.78 ± 0.00 [27.78, 27.78] | 24,321 | 115.13 |
| CNN (log-mel) | 3 | 27.08 ± 3.61 [18.12, 36.05] | 0.79 ± 0.06 [0.65, 0.93] | 0.63 ± 0.07 [0.45, 0.80] | 0.23 ± 0.04 [0.12, 0.34] | 64.58 ± 45.21 [0.00, 100.00] | 14.84 ± 13.59 [0.00, 48.59] | 287,138 | 22.99 |
| LFCC-LCNN | 3 | 27.08 ± 3.61 [18.12, 36.05] | 0.77 ± 0.03 [0.70, 0.84] | 0.66 ± 0.04 [0.57, 0.75] | 0.15 ± 0.07 [0.00, 0.32] | 69.79 ± 11.83 [40.40, 99.18] | 34.11 ± 15.15 [0.00, 71.75] | 269,826 | 14.59 |
| WavLM frozen + MLP | 3 | 35.42 ± 3.61 [26.45, 44.38] | 0.74 ± 0.03 [0.68, 0.81] | 0.66 ± 0.06 [0.52, 0.80] | 0.13 ± 0.04 [0.03, 0.23] | 40.62 ± 14.32 [5.05, 76.20] | 17.19 ± 4.48 [6.06, 28.32] | 9,029 | 9.3 |
| Fusion concat | 3 | 20.83 ± 3.61 [11.87, 29.80] | 0.85 ± 0.02 [0.81, 0.89] | 0.74 ± 0.02 [0.69, 0.80] | 0.16 ± 0.04 [0.06, 0.26] | 58.33 ± 25.26 [0.00, 100.00] | 16.67 ± 8.25 [0.00, 37.16] | 319,687 | 27.39 |
| Fusion gated | 3 | 18.75 ± 0.00 [18.75, 18.75] | 0.87 ± 0.04 [0.77, 0.96] | 0.70 ± 0.04 [0.59, 0.81] | 0.19 ± 0.06 [0.04, 0.33] | 72.92 ± 29.04 [0.79, 100.00] | 25.31 ± 23.07 [0.00, 82.62] | 336,199 | 24.89 |

EER/coverage/selective risk in %, others raw. Coverage and risk use the validation-fixed three-state bands.

## 2. Cost (one 4 s segment, batch 1; CPU, median of 10 runs)

| model | params | flops | cpu_ms_backend | cpu_ms_end_to_end | gpu_ms | note |
|---|---|---|---|---|---|---|
| LR (MFCC) | 121 | - | - | 2.17 | n/a (no GPU) | - |
| RF (MFCC) | 7,900 | - | - | 46.66 | n/a (no GPU) | - |
| SVM (MFCC) | 19,481 | - | - | 2.55 | n/a (no GPU) | - |
| LR (LFCC) | 121 | - | - | 2.28 | n/a (no GPU) | - |
| RF (LFCC) | 8,416 | - | - | 36.54 | n/a (no GPU) | - |
| SVM (LFCC) | 25,894 | - | - | 2.52 | n/a (no GPU) | - |
| LR (CQCC) | 121 | - | - | 125.7 | n/a (no GPU) | - |
| RF (CQCC) | 10,584 | - | - | 150.87 | n/a (no GPU) | - |
| SVM (CQCC) | 24,321 | - | - | 115.13 | n/a (no GPU) | - |
| CNN (log-mel) | 287,138 | 2,355,471,872 | 21.85 | 22.99 | n/a (no GPU) | - |
| LFCC-LCNN | 269,826 | 651,885,440 | 20.58 | 14.59 | n/a (no GPU) | - |
| WavLM frozen + MLP | 9,029 | 17,600 | 0.11 | 9.3 | n/a (no GPU) | +39,556 frozen encoder params (tiny-random:0); end-to-end includes encoder |
| Fusion concat | 319,687 | 651,984,064 | 12.89 | 27.39 | n/a (no GPU) | +39,556 frozen encoder params (tiny-random:0); end-to-end includes encoder |
| Fusion gated | 336,199 | 652,016,832 | 17.28 | 24.89 | n/a (no GPU) | +39,556 frozen encoder params (tiny-random:0); end-to-end includes encoder |

## 3. Fusion ablation A-E (test)

| model | seeds | eer | auc | f1 | ece | params | cpu_ms_end_to_end |
|---|---|---|---|---|---|---|---|
| A: LFCC-LCNN only | 3 | 27.08 ± 3.61 [18.12, 36.05] | 0.77 ± 0.03 [0.70, 0.84] | 0.66 ± 0.04 [0.57, 0.75] | 0.15 ± 0.07 [0.00, 0.32] | 269,826 | 14.59 |
| B: WavLM (frozen) only | 3 | 35.42 ± 3.61 [26.45, 44.38] | 0.74 ± 0.03 [0.68, 0.81] | 0.66 ± 0.06 [0.52, 0.80] | 0.13 ± 0.04 [0.03, 0.23] | 9,029 | 9.3 |
| C: Concatenation | 3 | 20.83 ± 3.61 [11.87, 29.80] | 0.85 ± 0.02 [0.81, 0.89] | 0.74 ± 0.02 [0.69, 0.80] | 0.16 ± 0.04 [0.06, 0.26] | 319,687 | 27.39 |
| D: Late fusion | 3 | 18.75 ± 0.00 [18.75, 18.75] | 0.87 ± 0.03 [0.80, 0.95] | 0.73 ± 0.08 [0.53, 0.93] | 0.22 ± 0.05 [0.10, 0.34] | 278,856 | 23.89 |
| E: Gated fusion | 3 | 18.75 ± 0.00 [18.75, 18.75] | 0.87 ± 0.04 [0.77, 0.96] | 0.70 ± 0.04 [0.59, 0.81] | 0.19 ± 0.06 [0.04, 0.33] | 336,199 | 24.89 |

Paired test-set comparisons against the single branch with the lowest validation EER. A negative delta favors fusion.

| seed | fusion | vs | delta_eer | ci_lo | ci_hi | p_bootstrap | p_permutation |
|---|---|---|---|---|---|---|---|
| 1 | fusion_concat | LFCC-LCNN | -0.125 | -0.3125 | 0.125 | 0.628 | 0.3174 |
| 1 | fusion_gated | LFCC-LCNN | -0.125 | -0.3125 | 0.0 | 0.22 | 0.5269 |
| 2 | fusion_concat | LFCC-LCNN | 0.0 | -0.125 | 0.1875 | 1 | 1 |
| 2 | fusion_gated | LFCC-LCNN | -0.0625 | -0.1875 | 0.0625 | 0.996 | 0.4112 |
| 3 | fusion_concat | LFCC-LCNN | -0.0625 | -0.25 | 0.0625 | 1 | 0.6826 |
| 3 | fusion_gated | LFCC-LCNN | -0.0625 | -0.25 | 0.0 | 0.848 | 0.9022 |

Complementarity (seed 1): {"n": 32, "errors_a": 15, "errors_b": 13, "errors_both": 7, "jaccard_error_overlap": 0.3333333333333333, "score_correlation_spearman": 0.042155425219941346}

## 4. Robustness matrix (test EER %, mean ± std over seeds and parameters within category)

| model | clean | compression | noise | resampling | reverb | telephone | unseen gen. (all folds) |
|---|---|---|---|---|---|---|---|
| CNN (log-mel) | 27.1 ± 3.6 | 27.8 ± 4.5 | 40.3 ± 9.9 | 36.1 ± 7.5 | 36.1 ± 6.1 | 42.7 ± 2.6 | not run |
| Fusion concat | 20.8 ± 3.6 | 28.5 ± 3.3 | 35.4 ± 9.3 | 27.1 ± 5.4 | 33.3 ± 8.8 | 46.9 ± 3.4 | not run |
| LFCC-LCNN | 27.1 ± 3.6 | 34.0 ± 3.3 | 42.7 ± 10.8 | 41.7 ± 14.7 | 40.3 ± 6.3 | 56.2 ± 5.6 | 60.9 ± 24.7 |
| SVM (LFCC) | 43.8 ± 0.0 | 25.0 ± 0.0 | 36.5 ± 6.9 | 47.9 ± 12.5 | 45.8 ± 3.1 | 65.6 ± 3.4 | 45.3 ± 26.5 |
| WavLM frozen + MLP | 35.4 ± 3.6 | 32.6 ± 2.8 | 36.5 ± 8.4 | 34.0 ± 3.3 | 47.2 ± 8.9 | 54.2 ± 5.1 | not run |

Full long table: `robustness_long.csv`. ![](figures/eer_vs_snr.png)

## 5. Unseen-generator rotations (EER %, test speakers; held-out family never seen in train/val)

| fold | model | seeds | seen | unseen |
|---|---|---|---|---|
| holdout-neural_waveform | lfcc_lcnn | 2 | 28.1 ± 4.4 | 34.4 ± 30.9 |
| holdout-neural_waveform | svm_lfcc | 2 | 31.2 ± 0.0 | 12.5 ± 0.0 |
| holdout-source_filter_vocoder | lfcc_lcnn | 2 | 33.3 ± 11.8 | 50.0 ± 0.0 |
| holdout-source_filter_vocoder | svm_lfcc | 2 | 33.3 ± 0.0 | 50.0 ± 0.0 |
| holdout-spectral_filtering | lfcc_lcnn | 2 | 16.7 ± 23.6 | 84.4 ± 13.3 |
| holdout-spectral_filtering | svm_lfcc | 2 | 16.7 ± 0.0 | 37.5 ± 0.0 |
| holdout-spectral_inversion | lfcc_lcnn | 2 | 28.1 ± 4.4 | 75.0 ± 0.0 |
| holdout-spectral_inversion | svm_lfcc | 2 | 25.0 ± 0.0 | 81.2 ± 0.0 |

## 6. Calibration, abstention, uncertainty

| model | ece_raw | ece_temperature |
|---|---|---|
| cnn_logmel | 0.199 | 0.2327 |
| fusion_concat | 0.1388 | 0.1564 |
| fusion_gated | 0.1987 | 0.1865 |
| lfcc_lcnn | 0.1793 | 0.1528 |
| lr_cqcc | 0.1948 | 0.2193 |
| lr_lfcc | 0.2875 | 0.2022 |
| lr_mfcc | 0.1176 | 0.1776 |
| rf_cqcc | 0.1763 | 0.185 |
| rf_lfcc | 0.1309 | 0.1493 |
| rf_mfcc | 0.1766 | 0.1517 |
| svm_cqcc | 0.2363 | 0.1783 |
| svm_lfcc | 0.1569 | 0.2141 |
| svm_mfcc | 0.2198 | 0.1354 |
| wavlm_frozen_mlp | 0.12 | 0.1315 |

Ensemble over seeds: {"members": 3, "eer_ensemble_mean": 0.25, "auroc_std_predicts_error": 0.38056680161943324}

OOD (Mahalanobis on LCNN embeddings, fold model): {"fold": "holdout-neural_waveform", "auroc_unseen_family_vs_in_dist": 1.0, "flag_rate_in_dist": 0.07142857142857142, "flag_rate_unseen_family": 1.0}

![](figures/reliability_lcnn_raw.png) ![](figures/reliability_lcnn_temp.png) ![](figures/coverage_risk.png)

EER by duration (LFCC-LCNN seed 1):

| duration_bin | n | eer |
|---|---|---|
| (2.0, 4.0] | 17 | 0.2 |
| (4.0, 6.0] | 13 | 0.6 |

## 7. Explainability sanity checks

```json
{
  "picks": {
    "clear_genuine": "spk07_g04",
    "clear_synthetic": "spk07_gen_upsample_00",
    "ambiguous": "spk07_gen_warp_00"
  },
  "clear_genuine": {
    "audio_id": "spk07_g04",
    "p": 0.19031863132475083,
    "ig_completeness_delta_zeros": -0.010708779096603394,
    "ig_completeness_delta_mean": -0.007358253002166748,
    "corr_abs_ig_zero_vs_mean_baseline": 0.5621753188862058,
    "spearman_trained_vs_random": 0.7578573392461748,
    "deletion_auc_attributed": -0.20247042998671533,
    "deletion_auc_random": 0.14564779177308085,
    "occlusion_time_max_drop": -0.013619542121887207,
    "occlusion_freq_max_drop": 0.013672351837158203
  },
  "clear_synthetic": {
    "audio_id": "spk07_gen_upsample_00",
    "p": 0.9965270495385739,
    "ig_completeness_delta_zeros": 0.021890729665756226,
    "ig_completeness_delta_mean": -0.009180665016174316,
    "corr_abs_ig_zero_vs_mean_baseline": 0.7334551042722086,
    "spearman_trained_vs_random": 0.7960919769207525,
    "deletion_auc_attributed": 0.025164312869310437,
    "deletion_auc_random": 2.345195677131415,
    "occlusion_time_max_drop": 0.3836090564727783,
    "occlusion_freq_max_drop": 3.9249983727931976
  },
  "ambiguous": {
    "audio_id": "spk07_gen_warp_00",
    "p": 0.3032202521341672,
    "ig_completeness_delta_zeros": -0.004592344164848328,
    "ig_completeness_delta_mean": 0.002440139651298523,
    "corr_abs_ig_zero_vs_mean_baseline": 0.5246031384698376,
    "spearman_trained_vs_random": 0.7557866811625297,
    "deletion_auc_attributed": -0.07708302810788155,
    "deletion_auc_random": 0.29999082460999493,
    "occlusion_time_max_drop": 0.019525527954101562,
    "occlusion_freq_max_drop": 0.06420320272445679
  }
}
```

![](figures/xai_example.png)

## 8. Error analysis (LFCC-LCNN seed 1)

Worst false accepts:

| audio_id | generator_id | generator_family | duration | p | logit | speaker_id |
|---|---|---|---|---|---|---|
| spk07_gen_warp_01 | gen_warp | spectral_filtering | 4.6128 | 0.2536 | -0.7835 | spk07 |
| spk02_gen_warp_00 | gen_warp | spectral_filtering | 5.5771 | 0.2561 | -0.7738 | spk02 |
| spk02_gen_warp_01 | gen_warp | spectral_filtering | 4.9801 | 0.2602 | -0.7582 | spk02 |

Worst false rejects:

| audio_id | generator_id | generator_family | duration | p | logit | speaker_id |
|---|---|---|---|---|---|---|
| spk02_g05 | bonafide | bonafide | 5.7328 | 0.3953 | -0.3084 | spk02 |
| spk02_g01 | bonafide | bonafide | 1.9839 | 0.3853 | -0.339 | spk02 |
| spk02_g00 | bonafide | bonafide | 4.3832 | 0.3716 | -0.3812 | spk02 |
| spk02_g03 | bonafide | bonafide | 4.7472 | 0.3654 | -0.4006 | spk02 |
| spk07_g01 | bonafide | bonafide | 5.3912 | 0.3639 | -0.4053 | spk07 |
| spk02_g06 | bonafide | bonafide | 4.3214 | 0.3624 | -0.41 | spk02 |
| spk07_g05 | bonafide | bonafide | 4.796 | 0.3513 | -0.4453 | spk07 |
| spk02_g02 | bonafide | bonafide | 2.5704 | 0.3406 | -0.4795 | spk02 |
| spk02_g04 | bonafide | bonafide | 2.0634 | 0.3402 | -0.4808 | spk02 |
| spk02_g07 | bonafide | bonafide | 2.4559 | 0.3259 | -0.5276 | spk02 |

## 9. Data audit

Shortcut probe EER: 0.450. Flags: ['bandwidth_hz: SMD=-0.14, KS=0.27', 'silence_ratio: SMD=+0.29, KS=0.16']
