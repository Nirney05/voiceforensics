# VoiceForensics rubric verification

Verified on 7 December 2026 (IST), using Python 3.12 with the pinned CPU dependencies, the bundled procedural toy corpus, a fresh PostgreSQL 16 database, and Chromium. The final 85-point submission gate remains open pending the official speech evaluation and submission materials.

## Software checks

- All **100 Python tests** passed. Ruff and mypy also passed. The checks cover data integrity, leakage, preprocessing, the models, evaluation, uncertainty, and the API.
- A clean npm install, TypeScript, lint and the production build passed. Chromium verified the desktop and mobile flow through upload, playback, visualizer model changes, MP3 robustness, and deletion. A WAV just below 20 MiB uploaded through the web proxy.
- WAV, MP3, and FLAC with an unspecified frame count each returned a three-model result, then the server deleted the audio. Uploads at 0.5 and 121 seconds returned HTTP 422.
- Four simultaneous PostgreSQL 16 startup attempts initialized the same fresh database successfully after the fix. A separate worker passed the partial-frame timeline, MP3 robustness, result purge, and temporary-audio deletion checks.
- All **32 API jobs** completed with eight concurrent clients in 22.9 seconds while other checks were running. Median end-to-end latency was 5.10 seconds.
- Docker Compose configuration validation and the PostgreSQL 16 container test passed. The application image builds remain unverified. The web builder needed the Cloud CA to reach npm. With that CA it installed dependencies, then ran out of storage preparing a filesystem layer. The API image build was stopped to free storage for the test runs.

## Rubric checks

| # | Category | What the rerun verified | Remaining evidence |
|---|---|---|---|
| 1 | Problem framing | The protocol scopes TTS and voice conversion as the core and reports replay separately. The UI and API use three neutral outcomes. | Test the research hypotheses on speech. |
| 2 | Data and leakage | Rebuilt manifests and deduplication clusters. The speaker split and all four held-out-family splits passed. Tests rejected invalid manifests, tampered split hashes, and unauthorized protected-split access. | Run the complete official partitions and review the external dataset licences. |
| 3 | Preprocessing | DSP checks passed for resampling, feature shapes, segmentation, codecs, noise, reverb, and class-symmetric augmentation. The toy audit measured a nuisance-only EER of 45.0% and flagged differences in bandwidth and silence ratio. | Test amplitude and silence policies on speech. |
| 4 | Features and baselines | Measured 14 model configurations across three seeds, for 42 rows. MFCC, LFCC and CQCC were compared on the same toy speaker split. | Measure performance on official speech partitions. |
| 5 | Advanced models | RawNet2 and the WavLM fine-tuning paths passed their shape and freezing tests. A separate checksum-verified pretrained WavLM Base Plus run produced finite 2 × 13 × 768 embeddings for two four-second synthetic waveforms. The classifier head updated while the encoder stayed frozen. | Measure trained performance and deployment cost with the pretrained encoder on speech. |
| 6 | Fusion and ablation | The five-way ablation ran for all three seeds. All six paired confidence intervals included zero. The reference branch now comes from validation EER before test data is opened. Late fusion reuses the existing locked predictions. | Confirm the ablation and paired comparisons on speech. |
| 7 | Evaluation and statistics | The toy rerun produced EER, AUC, F1, calibration error, seed summaries, intervals, and per-generator results. The t-DCF unit tests passed on fixtures. The audit log recorded 328 unique protected evaluations. | Run the official ASVspoof scorer with its ASV scores and audio partitions. |
| 8 | Robustness and transfer | Measured 270 runs across 18 conditions including clean audio. Four held-out-generator rotations completed with two models and two seeds per rotation. | Measure conditions and unseen generators on speech. |
| 9 | Explainability and uncertainty | The timeline, Integrated Gradients, Grad-CAM, occlusion, calibration, abstention, and OOD paths ran. The toy held-out-family OOD AUROC was 1.000. | Validate attribution and uncertainty on real inputs. |
| 10 | Application and privacy | Consent, uploads, job processing, visualization, model comparison, robustness, and deletion passed in the API and browser checks. | Complete full Docker deployment verification. |
| 11 | Reproducibility | The complete rerun took about 51 minutes on the two-CPU quota. After the fusion fix, the resumed run reused the 27 classical checkpoints freshly trained earlier in this rerun. Seeds and split hashes were recorded. The archive preserves the bundled demo checkpoints. | Run the project on the official corpus and a fully verified deployment stack. |
| 12 | Report and ethics | The rerun generated tables, figures, limitations, and error analysis. The UI and API preserve the research-use framing. | Finish the real-speech report, slides, and recorded demo. |

Gates 1 and 4 have toy-corpus evidence. Gates 2 and 3 have verified software paths and toy results. They still need the pretrained baseline and fusion evidence on speech for the research submission. ASVspoof audio and scoring inputs were absent. The reported ASVspoof 2019 LA archive is approximately 7.6 GB before extraction, beyond the available workspace storage.

## Repeatability

The speaker-split hash matched the shipped benchmark. EER matched in 37 of 42 model-seed rows. The largest EER difference was LFCC-LCNN seed 2, which moved from 43.75% in the shipped benchmark to 25.00% in this rerun. The shipped environment used Python 3.13 and a CUDA-build PyTorch wheel on CPU. This rerun used Python 3.12 and the CPU-only PyTorch wheel. The cause of the difference remains unresolved. A separate training repeat of seed 2 here matched weights, validation scores, epoch selection, and abstention thresholds exactly.

## Results and fixes

- The fresh headline tables and figures are in `reports/results/toy/`. Treat those metrics as procedural benchmark results.
- The rerun fixed test-selected fusion comparisons, concurrent PostgreSQL schema initialization, and decoding of valid streaming FLAC uploads.
- The pretrained encoder check used the public Microsoft checkpoint at revision `4c66d4806a428f2e922ccfa1a962776e232d487b`. The main toy reproduction used the project's tiny random-initialized WavLM configuration. The archive contains no external model weights or real audio.

[Pretrained WavLM checkpoint and licence reference](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b) · [ASVspoof 2019 dataset record](https://datashare.ed.ac.uk/handle/10283/3336)
