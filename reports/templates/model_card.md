# Model card: <model name> <version>

- **Architecture / checkpoint**: <e.g. LFCC-LCNN, runs/EXP-001/lfcc_lcnn/seed1, sha256 ...>
- **Training data**: <dataset, split name + hash, generators seen, languages, licence ids>
- **Preprocessing**: <preprocessing_version>; 16 kHz mono; 4 s windows / 1 s overlap; clip score = mean window logit
- **Calibration**: temperature T = <...> fitted on <val split>; three-state band [t_low, t_high] = <...> at 5% target risk
- **Intended use**: research and triage of speech recordings for signs of TTS / VC synthesis, as one input among others.
- **Out-of-scope use**: proof of authenticity, legal evidence on its own, speaker identification, decisions about a
  person without human review, partial / spliced audio, music or non-speech audio.
- **Metrics (measured, locked test)**: EER <..> (95% CI ..), AUC, F1 at validation threshold, ECE before/after
  temperature, coverage and selective risk; per-generator and held-out-family EER; robustness matrix row.
- **Known failure modes**: <from error analysis: generator families, short clips, noise / codec conditions>
- **Uncertainty**: seeds, bootstrap CIs; disagreement across models and OOD distance are surfaced in the API.
- **Licence**: code MIT; weights inherit the most restrictive training-data licence (<...>); SSL encoder licence <...>.
