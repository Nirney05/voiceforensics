# Class-symmetry audit: asvspoof2019_la_train

Genuine n=2580, synthetic n=22800. Thresholds: {'smd': 0.2, 'ks': 0.15, 'tvd': 0.1, 'probe_eer': 0.35}

| feature | genuine | synthetic | SMD | KS / TVD | flag |
|---|---|---|---|---|---|
| duration_s | 3.24 | 3.2 | +0.03 | 0.13 | no |
| rms_dbfs | -18.8 | -18.5 | +0.15 | 0.10 | no |
| processed_rms_dbfs | -18.8 | -18.5 | +0.15 | 0.10 | no |
| bandwidth_hz | 3.77e+03 | 3.56e+03 | -0.15 | 0.07 | no |
| silence_ratio | 0.408 | 0.276 | -0.63 | 0.34 | **yes** |
| leading_silence_s | 0.625 | 0.325 | -0.38 | 0.36 | **yes** |
| trailing_silence_s | 0.2 | 0.25 | +0.01 | 0.13 | no |
| clipping_ratio | 1.95e-05 | 2.05e-05 | +0.24 | 0.14 | **yes** |
| dc_offset | -1.44e-08 | 1.15e-07 | +0.19 | 0.16 | **yes** |
| original_sample_rate | - | - | - | 0.00 | no |
| codec | - | - | - | 0.00 | no |

Shortcut probe (LR on duration_s, leading_silence_s, trailing_silence_s, silence_ratio, rms_dbfs, bandwidth_hz; speaker-grouped CV): EER = 0.351 (measured). Chance is 0.5.

Medians shown. Flags are prompts to investigate, not automatic failures.
