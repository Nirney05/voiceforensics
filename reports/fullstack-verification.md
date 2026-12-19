# VoiceForensics application verification

Verified on 7 December 2026 (IST). The browser ran against the production Next.js build, FastAPI, a separate inference worker, and a fresh PostgreSQL 16.2 database.

| Rubric requirement | Verified behavior |
|---|---|
| Landing and upload | Chromium checked the research framing, drag and drop, preview playback, consent, invalid file type, and a clip shorter than the allowed duration. The API accepted WAV, MP3, and streaming FLAC and rejected a 121-second recording. An upload just below 20 MiB passed through the web proxy. |
| Inference and queue | All three procedural demo clips reached their expected states. Selecting CNN alone returned only its result. PostgreSQL contained the finished analyses and segment rows. With eight concurrent clients, all 32 jobs completed in 33.9 seconds, with a median end-to-end latency of 7.88 seconds during the test run. |
| Dashboard and visualizer | Chromium checked calibration and warnings, waveform and spectrogram rendering, playback, segment scores, occlusion, and switching the visualizer model. The analysis and robustness pages fit within a 390-pixel viewport. |
| Model comparison and robustness | The dashboard showed the selected models and their versions. The browser submitted MP3 compression, noise, telephone encoding, reverberation, and resampling jobs and displayed their before-and-after scores. PostgreSQL recorded each comparison. |
| Privacy and retention | Audio was encrypted on disk. Temporary uploads were deleted after analysis. A deliberately short retention window removed the robustness action while the page was open, returned HTTP 410 for a new robustness request, and was swept from storage. Manual deletion removed the server file and browser playback copy while preserving results across reload. A retained upload could still be used after the API restarted with the configured key. |
| Automated checks | 101 Python tests, Ruff, mypy, TypeScript, ESLint, the production web build, and Docker Compose configuration passed. |

The upload page reads the available models and upload policy from the API. Temporary deletion is the default. Select a retention window to use the robustness lab. The results page reads recording availability from the API, including for results created before this change. The hosted preview uses HTTPS.

The [rubric verification](rubric-verification.md) covers the three-seed research benchmark and its repeatability limits. Official ASVspoof evaluation still requires the dataset and scoring inputs. Docker Compose configuration and the PostgreSQL container were checked separately. The application image builds remain unverified because the earlier Cloud build exceeded the available storage.

## Run from the project root

- Run `make install`, then `make serve` and `make web` in separate terminals. The default local API uses SQLite and an embedded worker.
- Run `make test lint typecheck` and `make web-build` to verify Python and frontend code.
- With the API running, `make demo-e2e` exercises the three procedural clips and `make loadtest` checks concurrent jobs.

The individual test logs for this verification are in `reports/verification/fullstack/`.
