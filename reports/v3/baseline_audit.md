# VoiceForensics 3.0: baseline audit

Date: 2026-12-09. Commit `b374086` (plus one uncommitted line in `reports/registry/asvspoof2019.jsonl`).
Status: **baseline established**. Every result below was measured in this audit or read from an artifact named
beside it. Nothing is projected unless marked *estimate*.

## 1. Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home 10.0.26300 |
| CPU / RAM | Intel i5-12450H / 15.7 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB |
| Free disk | 128.6 GB on C: (project data 14.3 GB, feature cache 22.2 GB) |
| Execution profile | **Profile 2 (limited hardware)**, Profile 3 partly reachable (single GPU, small batches) |

## 2. Baseline checks (run in this audit)

| Check | Command | Result |
|---|---|---|
| Python tests | `.venv\Scripts\python.exe -m pytest -q` | **109 passed**, 0 failed |
| Lint | `python -m ruff check src tests scripts` | passed |
| Types | `python -m mypy` | no issues in 81 files |
| Web dependencies | `npm audit --omit=dev` (in `web`) | 0 vulnerabilities |
| App start | `.\dev.ps1 demo` | web on :3000 answers 200; API on :8000 answers 200 after about 30 s startup |
| Browser tests | `npm run test:e2e` | **not run in this audit** |

## 3. Data inventory

| Dataset | State | Clips | Notes |
|---|---|---|---|
| Procedural toy corpus | present | about 196 | smoke tests only; never a real-world claim |
| ASVspoof 2019 LA | downloaded, extracted, manifest built | train 25,380 / dev 24,844 / eval 71,237 | official split hash `7c8c220c…`; eval locked |
| ASVspoof 2021 LA / DF, ASVspoof 5, In-the-Wild, MLAAD, WaveFake | **not acquired** | - | licence and disk review needed first (see section 7) |

Class balance (train): 2,580 genuine / 22,800 synthetic, ratio 8.8 : 1.

## 4. Model inventory on real speech (ASVspoof 2019 LA)

| Model | Trainable params | Pilot dev EER (3,000 clips) | Full-train dev EER | State |
|---|---|---|---|---|
| LR on LFCC (EXP-010) | 121 | 16.1 % | **11.2 %** | complete, 1 seed |
| LFCC-LCNN (EXP-001) | 270,338 | 2.6 % | - | full run seed 1 **interrupted**: `best.pt` written 03:35, no `run.json` |
| Frozen WavLM-base-plus + MLP (EXP-002) | 198,927 (+94.7 M frozen) | 1.3 % | - | not started on full data |
| Concat fusion (EXP-003) | 415,889 (+94.7 M frozen) | 0.75 % | - | not started on full data |

Pilot dev sets are a few hundred clips: pilot EERs are indicative only.
LR full-train dev, threshold 0.5: accuracy 93.7 %, synthetic recall 96.6 %, **genuine recall 68.3 %**,
balanced accuracy 82.5 % (all-synthetic baseline accuracy is 89.7 %).

Not present in the code: AASIST, RawBoost-style augmentation, XLS-R / wav2vec 2.0, LoRA, partial WavLM
fine-tuning, silence trimming in preprocessing, safetensors checkpoints.

## 5. Actual versus advertised

- README states real-speech results are still to come. **Accurate.**
- `reports/go_no_go.md` says NO-GO for real-world claims. **Still correct.**
- The deployed checkpoints are toy-corpus demo models. The UI banner says results are estimates. **Accurate.**

## 6. Findings

| ID | Sev | Finding | Files | Root cause | Reproduction | Correction | Acceptance test |
|---|---|---|---|---|---|---|---|
| F-001 | P1 | Classical models ignore 8.8 : 1 class imbalance; genuine recall 68 % at default threshold | `src/vf/models/classical.py:33-37` | sklearn estimators built without `class_weight`; neural loop corrects (`train/loop.py:81-87`), classical path does not | score `runs/research/asvspoof2019/EXP-010/lr_lfcc/seed1/val_clips.parquet` at p ≥ 0.5 | apply the same `balance` strategy to classical models | unit test: on an imbalanced fixture, the built estimator has balanced class weights; dev genuine recall rises |
| F-002 | P1 | Silence shortcut on ASVspoof 2019 LA | preprocessing | genuine clips carry more leading silence (median 0.63 s vs 0.33 s, SMD -0.63) | `reports/audit/asvspoof2019_la_train.md`: nuisance-only probe EER 0.351 | optional energy-based leading/trailing trim, shared by training and inference; ablate trimmed vs untrimmed | probe EER after trimming moves toward 0.5; trim is identical in train and serve paths |
| F-003 | P1 | Full LCNN run interrupted, leaving an orphan checkpoint | `runs/research/asvspoof2019/EXP-001/lfcc_lcnn/seed1` | process stopped before `run.json` was written | directory has `best.pt` only | re-run with resume; refuse orphan checkpoints during selection | selection ignores runs without `run.json` |
| F-004 | P2 | No training-time augmentation | `src/vf/train` | robustness transforms exist for evaluation only | grep shows no augmentation hook in the training loop | class-symmetric augmentation reusing the robustness transforms, with codec, noise and RawBoost-style options | each augmentation is applied to both classes at the same rate (test) |
| F-005 | P2 | Speech encoder is frozen only; no partial fine-tuning or larger SSL | `src/vf/models` | out of scope in the earlier plan | - | top-k layer unfreezing for WavLM with fp16 and gradient checkpointing within 4 GB | frozen layers unchanged, unfrozen layers updated (ML-002 variant) |
| F-006 | P2 | No AASIST reproduction | `src/vf/models` | not implemented | - | port AASIST(-L) from the clovaai reference | forward/backward and shape tests; dev EER recorded |
| F-007 | P2 | Classical checkpoints are pickles (`joblib`) | `src/vf/inference.py:82` | sklearn format | - | already guarded: SHA-256 must match the registry before loading. Keep the guard; document; move neural checkpoints to safetensors | SEC-004: mismatched hash refuses load |
| F-008 | P3 | API takes about 30 s to start | `vf serve` | model loading at startup | `.\dev.ps1 serve` | measure, then decide on lazy loading or warm-up | readiness stays false until models load |
| F-009 | P3 | Training ran overnight on 9 Dec while notes said it was on hold | process | - | run timestamps 02:27-03:35 | require explicit `--confirm` for full runs | full run refuses without the flag |

## 7. Blocked or needing the owner's decision

| Item | Why it needs the owner | Size *estimate* |
|---|---|---|
| ASVspoof 2021 LA / DF eval | licence acceptance (ODC-By on Zenodo, to be verified) | LA about 7 GB, DF about 35 GB |
| In-the-Wild | licence terms to be read and accepted | about 8 GB |
| ASVspoof 5 | registration agreement on the owner's behalf | over 100 GB; exceeds sensible local disk |
| Full neural training on 2019 LA | about 7-8 h of GPU time (*estimate* from pilot: about 45-55 min per run, 9 runs) | - |
| XLS-R 300 M fine-tuning | does not fit 4 GB VRAM | needs a rented GPU (cost) |

## 8. Prioritised backlog

1. F-001 class weighting for classical models (small, test first).
2. F-002 silence trimming plus shortcut ablation.
3. F-004 class-symmetric training augmentation.
4. F-003 complete the planned 2019 LA runs (owner go-ahead for GPU time).
5. F-006 AASIST(-L); F-005 partial WavLM fine-tuning.
6. External evaluation on 2021 LA / DF and In-the-Wild (owner licence decision).
7. Calibration, abstention thresholds, locked evaluation, reports, then UI, security and deployment phases.
