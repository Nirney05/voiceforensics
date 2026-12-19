# VoiceForensics: <title>

> Every number below is either **measured** (with split name + hash, seeds, and the command that produced it)
> or **placeholder**. Thresholds and calibration come from validation data only.

## 1. Introduction
Problem, threat model (TTS / VC core; replay as separate extension), research questions H1-H5 from
`reports/protocol.md`, and what the tool must never claim.

## 2. Related work
Condensed from `reports/literature.md`. State plainly what is not novel (handcrafted + SSL fusion exists).

## 3. Methods
Data and licences; manifests; split schemes and leakage checks; preprocessing and augmentation policy;
features (MFCC, LFCC, CQCC, log-mel); models (classical, CNN, LFCC-LCNN with deviations, frozen WavLM, fusion
A-E); training harness; calibration, abstention, OOD; attribution methods and their sanity checks.

## 4. Experiments
Experiment registry ids (EXP-001...), seeds, budgets, hardware. Exact commands (`vf reproduce --profile ...`).

## 5. Results
Baseline table; cost table; ablation A-E with CIs and paired tests; robustness matrix; per-generator and
held-out-family results; calibration + abstention plots; OOD; error analysis. Negative results get the same
space as positive ones.

## 6. Limitations
Datasets (English-centric, synthetic attack sets age quickly, silence artefact), unseen generators, channel
effects, calibration shift, attribution is not localisation, small external sets, compute limits.

## 7. Ethics
Dual use (detectors can be used to tune generators), false accusations from false positives, consent and
retention, no speaker identification, licence compliance, wording in the UI.

## 8. Reproducibility
Commit tag, `requirements.lock`, Docker image digest, split hashes, access log of locked evaluations,
one-command reproduction of the headline table.
