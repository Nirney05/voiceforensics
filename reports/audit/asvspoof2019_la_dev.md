# Class-symmetry audit: asvspoof2019_la_dev

Genuine n=2548, synthetic n=22296. Thresholds: {'smd': 0.2, 'ks': 0.15, 'tvd': 0.1, 'probe_eer': 0.35}

| feature | genuine | synthetic | SMD | KS / TVD | flag |
|---|---|---|---|---|---|
| duration_s | 3.39 | 3.27 | -0.03 | 0.11 | no |
| rms_dbfs | -18.7 | -18.3 | +0.22 | 0.13 | **yes** |
| processed_rms_dbfs | -18.7 | -18.3 | +0.22 | 0.13 | **yes** |
| bandwidth_hz | 3.72e+03 | 3.5e+03 | -0.08 | 0.08 | no |
| silence_ratio | 0.443 | 0.279 | -0.93 | 0.42 | **yes** |
| leading_silence_s | 0.775 | 0.325 | -0.65 | 0.43 | **yes** |
| trailing_silence_s | 0.25 | 0.275 | -0.15 | 0.09 | no |
| clipping_ratio | 1.88e-05 | 1.99e-05 | +0.24 | 0.11 | **yes** |
| dc_offset | 2.41e-09 | 1.16e-07 | +0.19 | 0.17 | **yes** |
| original_sample_rate | - | - | - | 0.00 | no |
| codec | - | - | - | 0.00 | no |

Shortcut probe (LR on duration_s, leading_silence_s, trailing_silence_s, silence_ratio, rms_dbfs, bandwidth_hz; speaker-grouped CV): EER = 0.322 (measured). Chance is 0.5.

Medians shown. Flags are prompts to investigate, not automatic failures.
