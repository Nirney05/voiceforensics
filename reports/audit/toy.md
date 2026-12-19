# Class-symmetry audit: toy

Genuine n=100, synthetic n=96. Thresholds: {'smd': 0.2, 'ks': 0.15, 'tvd': 0.1, 'probe_eer': 0.35}

| feature | genuine | synthetic | SMD | KS / TVD | flag |
|---|---|---|---|---|---|
| duration_s | 4.24 | 4.37 | +0.14 | 0.10 | no |
| rms_dbfs | -25.4 | -25.2 | +0.00 | 0.06 | no |
| processed_rms_dbfs | -25.4 | -25.2 | +0.00 | 0.06 | no |
| bandwidth_hz | 5.64e+03 | 5.86e+03 | -0.14 | 0.27 | **yes** |
| silence_ratio | 0.128 | 0.144 | +0.29 | 0.16 | **yes** |
| leading_silence_s | 0.25 | 0.263 | +0.17 | 0.14 | no |
| trailing_silence_s | 0.25 | 0.275 | +0.14 | 0.14 | no |
| clipping_ratio | 0 | 0 | +0.00 | 0.00 | no |
| dc_offset | 7.91e-07 | 2.2e-07 | -0.09 | 0.15 | no |
| original_sample_rate | - | - | - | 0.00 | no |
| codec | - | - | - | 0.00 | no |

Shortcut probe (LR on duration_s, leading_silence_s, trailing_silence_s, silence_ratio, rms_dbfs, bandwidth_hz; speaker-grouped CV): EER = 0.450 (measured). Chance is 0.5.

Medians shown. Flags are prompts to investigate, not automatic failures.
