# VoiceForensics evaluation protocol (v0.1, frozen before any deep-model comparison)

**Scope and threat model.** Core attacks are text-to-speech (TTS) and voice conversion (VC) injected digitally
(ASVspoof "logical access" style), including TTS+VC hybrids. Replay is a labelled extension and is never pooled
into a core score (`attack_type == replay` gets its own slice). Out of scope: partial / spliced fakes, adversarial
attacks on the detector, speaker identification. Outputs are three-state estimates (likely genuine, likely
synthetic, inconclusive); the tool never claims authenticity, identity or legal proof.

**Falsifiable research questions.**
- H1 (fusion): concatenation or late fusion of LFCC-LCNN and frozen-WavLM lowers test EER versus the single
  branch with the lowest validation EER for each seed. Fix the comparator before opening the test set.
  Falsified if the paired-bootstrap 95% CI of the EER difference includes 0 for the majority of seeds.
- H2 (complementarity): the two branches fail on different clips (Jaccard overlap of errors < 0.5).
- H3 (generalisation): EER on held-out generator families exceeds seen-family EER for every model; the gap is
  reported per family and per generator, never only pooled.
- H4 (calibration): temperature scaling lowers ECE on seen-generator test data; on held-out families ECE stays
  higher. Falsified if held-out ECE is not higher than seen ECE.
- H5 (abstention): bands fixed on validation at 5% target risk keep selective risk below 10% on held-out families
  at coverage of at least 50%. Falsified otherwise; either outcome is reported.

**Data.** ASVspoof 2019 LA (train / dev / eval) is the core; ASVspoof 2021 LA/DF eval, In-the-Wild and MLAAD are
external evaluation sets. Licences and access terms are in `data/license_log.yaml` (checked 2026-11-13; WaveFake
unverified, In-the-Wild licence conflict noted). Audio is never committed or redistributed; manifests (Part D
schema, Parquet) and split files are. `vf validate-manifest` fails on any missing field, unknown licence id or
label / attack-type inconsistency. Every file is decoded once (`vf build-manifest`): duration, sample rate and a
SHA-256 of the decoded int16 PCM are measured, corrupt files are listed, not dropped silently.

**Splits** (`vf make-splits`, hashes stored next to each split and re-verified on every load):
1. *official*: protocol partitions; the only source of "official" numbers (dev -> `val`, eval -> `test`).
2. *speaker*: speaker-grouped train / val / test (70/15/15 by rows) for internal experiments. Groups are connected
   components over speaker id **and** duplicate cluster, so exact and near duplicates never straddle splits.
3. *unseen_gen*: one fold per held-out generator family (families are defined by waveform generator,
   `configs/generator_families.yaml`; unverified mappings are flagged). Held-out families never appear in train or
   val; their rows in train/val speakers are marked `unused`. Test keeps both seen and held-out synthetic clips
   from test speakers so both slices share one genuine pool. At least two rotations are always run (four on the
   toy corpus; four LA 2019 training families are available).
4. *external*: never used for any selection, threshold or calibration.
A random file-level split is never reported as a generalisation result.

**Leakage controls** (`vf check-leakage`, run in CI): no speaker overlap across train/val/test/external, no
held-out family or generator id in train/val, no identical PCM hash across splits, no near-duplicate cluster
across splits. Near duplicates: Haitsma-Kalker binary fingerprints (33 bands, 300-3000 Hz), candidate pairs from
exact sub-fingerprint hits plus 5-NN on a band-energy descriptor, verified at BER < 0.35 over +/-1 s of offsets.
The 0.35 threshold is the published music value and must be re-checked on 50 hand-labelled pairs per dataset.

**Class-symmetry audit** (`vf audit`): genuine vs synthetic distributions of duration, loudness, effective
bandwidth, silence ratio, leading and trailing silence, clipping, DC offset, original sample rate and codec.
Flags at |SMD| > 0.2, KS > 0.15 or TVD > 0.1. A *shortcut probe* (logistic regression on nuisance features only,
speaker-grouped CV) must stay near chance (EER > 0.35). ASVspoof 2019 LA is known to carry a silence-duration
artefact (Mueller et al., 2021); if the probe confirms it, the silence policy (trim vs keep) is ablated and both
results are reported. The toy corpus has a positive control (`--inject-silence-shortcut`) that the audit catches.

**Preprocessing policy** (one code path, `vf.audio.pipeline.Preprocessor`, for training, evaluation and the API):
SoundFile decode (ffmpeg fallback), originals read-only; mono by channel averaging; true band-limited resampling
to 16 kHz (torchaudio Kaiser-windowed sinc, width 64); DC removal; amplitude policy `none` by default (peak / RMS
normalisation are ablated later to show the choice does not remove cues). Windows of 4 s with 1 s overlap; the
last window is end-aligned; clips shorter than 4 s are repeat-padded; clips under 1 s are rejected and clips
under 2 s are flagged `short`; every window stores its parent clip and sample offsets. The `preprocessing_version`
(code version + config hash) is written into manifests, caches and run records.

**Augmentation.** Off for baselines. When on: noise at 20/10/0 dB SNR (white/pink/brown or a licensed noise
corpus), synthetic exponential-decay RIRs with RT60 0.3/0.6/0.9 s (or measured RIRs), MP3 at 128/64/32 kbps,
band-limiting, random gain, mild EQ. The augmenter has no label argument; one probability for both classes;
the audit compares op rates per class. The evaluation track is always clean (eval mode refuses an augmenter).

**Selection, calibration and thresholds.** Hyperparameters, checkpoints (best validation EER), temperature
scaling, three-state abstention bands (5% target risk, minimum support), late-fusion weights and OOD thresholds
are all fitted on validation data from training-seen generators. The code enforces this: these functions raise if
handed `test` or `external`. The test split is locked: evaluation requires `VF_LOCKED_EVAL=1`, every access is
appended to `reports/locked/access_log.jsonl`, and a second evaluation of the same checkpoint on the same split
hash is refused unless a reason is logged. Weeks 15-16 evaluate each final model exactly once.

**Metrics and statistics.** Class convention: synthetic = positive, higher score = more synthetic. Primary: EER
(ROC with linear interpolation). Also AUC, precision/recall/F1 at the validation EER threshold, ECE (15 equal-
width bins on P(synthetic)), coverage and selective risk, AURC. min t-DCF only where the protocol supplies ASV
scores (ASVspoof 2019 LA), computed with the organisers' scripts for official numbers (`vf.eval.tdcf` is a tested
re-implementation for development). Each configuration runs 3-5 seeds; tables report mean +/- std and a
t-interval over seeds. Per-set uncertainty: bootstrap CIs (1000 resamples, clustered by speaker when there are
enough speakers, otherwise class-stratified). Fusion versus best single branch: paired bootstrap and a paired
permutation test on calibrated log-odds. Every table states the split and split hash; per-generator EER is always
reported next to pooled EER.

**Robustness.** Deterministic transforms seeded by (clip, transform, parameter): white and pink noise at 20/10/0
dB, MP3 128/64/32 kbps, telephone (300-3400 Hz + 8 kHz mu-law / A-law), reverb (RT60 0.3/0.6/0.9 s), resampling
chains 16->8->16, 16->22.05->16, 16->11.025->44.1->16 kHz. During development the matrix is computed on
validation; the final matrix is computed once on the locked test set.

**Reporting.** Neutral wording only; negative results (for example "fusion does not help") are reported with the
same prominence; every number in prose is marked measured or placeholder; toy-corpus numbers are labelled as
pipeline checks, never as detection results.
