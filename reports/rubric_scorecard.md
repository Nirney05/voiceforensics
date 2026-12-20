# Rubric self-score (Part B), as delivered

> **Historical.** This score predates the real-speech runs and has not been redone. Since then, ASVspoof 2019 LA was
> trained and tested with pretrained WavLM, and In-the-Wild was tested once. Current results are in the
> [README](../README.md#results).

Scored against the four levels (Missing 0-30%, Partial 31-65%, Solid 66-90%, Excellent 91-100%). The repository
implements every task in Part C, but it has only been run on the procedural toy corpus, because ASVspoof /
In-the-Wild / MLAAD audio and pretrained WavLM weights have to be downloaded by you. Evidence categories are
scored on what has actually been *measured*, not on what the code could do.

| # | Category | Pts | Score | Level | One-line justification |
|---|---|---|---|---|---|
| 1 | Problem framing and threat model | 5 | 4.5 | Excellent | TTS/VC core, replay as separate slice in code; H1-H5 falsifiable; gap check with sources says fusion itself is not novel |
| 2 | Data governance and leakage control | 12 | 10 | Solid | Part D manifest + failing validator, licence log, official / speaker / unseen-gen / external splits, PCM-hash + fingerprint dedup, split hashes re-verified, TestGuard + access log, CI leakage job. Gaps: WaveFake licence unverified, ITW licence conflict, fingerprint threshold not calibrated on real pairs |
| 3 | Preprocessing and augmentation integrity | 7 | 6 | Solid | Sinc resampling with spectral tests, one pipeline for train/eval/API, label-free augmenter + rate audit, clean eval track enforced, metadata stored. Gap: amplitude-policy ablation not yet run |
| 4 | Features and baselines | 10 | 7 | Solid | MFCC/LFCC/CQCC x LR/RF/SVM + CNN + LFCC-LCNN on one split, 3 seeds. Gaps: toy only; LCNN layer widths not yet diffed against reference code |
| 5 | Advanced models | 8 | 4.5 | Partial | Frozen-WavLM head, layer study, fine-tuning groups, RawNet2 and cost profiling all implemented; pretrained WavLM never run (weights unreachable here), so "stable frozen baseline" is unproven |
| 6 | Fusion and ablation | 10 | 6 | Partial | A-E ablation with CIs, paired bootstrap + permutation tests, complementarity, params and latency. Evidence is toy with a random-init encoder, so it answers nothing about real fusion |
| 7 | Evaluation rigor and statistics | 12 | 9 | Solid | EER/AUC/F1/ECE/coverage-risk, multi-seed mean ± std + t-CI, speaker-cluster bootstrap, per-generator EER, thresholds from validation enforced. Gap: official ASVspoof scoring scripts not yet run; min t-DCF needs LA ASV scores |
| 8 | Robustness and unseen generators | 10 | 8 | Solid | Noise 20/10/0, MP3 128/64/32, telephone, reverb, resampling chains; 4 held-out-family rotations; every model x every transform with bootstrap CIs. Gap: RIRs are synthetic, not measured |
| 9 | Explainability and uncertainty | 8 | 7 | Solid | Timeline with correlated-window handling, IG (2 baselines) + Grad-CAM + occlusion with caveats, randomised-weights and deletion checks (reported even where they look weak), temperature scaling, abstention, OOD |
| 10 | Application, API and privacy | 6 | 5.5 | Excellent | All 7 endpoints + delete, typed schemas, queue worker, consent, retention, encryption at rest, redacted logs, persistent disclaimer, contract tests. Gap: Docker images not built in this environment |
| 11 | Reproducibility and engineering | 6 | 5 | Solid | Seeds, split hashes, preprocessing version, commit, hardware per run; `vf reproduce`; CI (ruff, mypy, pytest, leakage, web build); pinned lock. Gap: Docker untested here |
| 12 | Report, ethics and communication | 6 | 2.5 | Partial | Protocol, literature, deviations, risk register, templates exist; final report, slides and recorded demo need real results |
| | **Total** | **100** | **75** | | below the 85 final gate, as expected before real data |

**Automatic caps:** none triggered. No tuning on test (enforced in code), no random file-level split as a
headline, no "authenticity proven" wording anywhere (API test checks banned phrases).

**Gates.** Gate 1 (cat. 2 and 3 Solid): **pass**. Gate 2 (cat. 4 and 5 Solid): **not yet**, needs the pretrained
WavLM run. Gate 3 (cat. 6 Solid with full ablation): table and tests exist, **not yet** on real data. Gate 4 (cat. 8
and 9 Solid): **pass on toy**, re-check on ASVspoof. Final (>= 85): **not yet**.

**Single most valuable next action:** download ASVspoof 2019 LA, pin `microsoft/wavlm-base-plus` to a commit hash in
`configs/models/wavlm_frozen.yaml`, run `make reproduce`. That moves categories 4-8 on evidence alone (about +12).

**Top three risks now:** (1) the LA 2019 silence artefact inflating every model, so run the audit and the
silence-trim ablation first; (2) WavLM cost on CPU, so cache embeddings once and use a GPU for that step;
(3) In-the-Wild licence ambiguity, so resolve before using it in anything published.
