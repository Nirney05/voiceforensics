# Class-symmetry audit: asvspoof2019_la_train_trimmed

Genuine n=2580, synthetic n=22800. Thresholds: {'smd': 0.2, 'ks': 0.15, 'tvd': 0.1, 'probe_eer': 0.35}

| feature | genuine | synthetic | SMD | KS / TVD | flag |
|---|---|---|---|---|---|
| duration_s | 2.2 | 2.3 | +0.24 | 0.10 | **yes** |
| rms_dbfs | -17 | -17.2 | -0.05 | 0.06 | no |
| bandwidth_hz | 3.78e+03 | 3.56e+03 | -0.15 | 0.07 | no |
| silence_ratio | 0.0945 | 0.0569 | -0.38 | 0.18 | **yes** |
| leading_silence_s | 0 | 0 | +0.02 | 0.03 | no |
| trailing_silence_s | 0 | 0 | +0.04 | 0.03 | no |
| clipping_ratio | 2.91e-05 | 2.81e-05 | +0.08 | 0.09 | no |
| dc_offset | 1.48e-09 | 4.24e-09 | +0.03 | 0.03 | no |
| original_sample_rate | - | - | - | 0.00 | no |
| codec | - | - | - | 0.00 | no |

Shortcut probe (LR on duration_s, leading_silence_s, trailing_silence_s, silence_ratio, rms_dbfs, bandwidth_hz; speaker-grouped CV): EER = 0.410 (measured). Chance is 0.5.

Medians shown. Flags are prompts to investigate, not automatic failures.
