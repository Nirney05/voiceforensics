# VoiceForensics

A research pipeline and compact web app that estimates whether speech is **likely genuine**, **likely synthetic**
(TTS / voice conversion) or **inconclusive**, shows which time regions the models were sensitive to, and reports
calibrated uncertainty and degradation under noise, compression and unseen generators.

It cannot prove authenticity, identify speakers, or serve as legal evidence on its own.

> **Status.** The bundled models and results use a procedurally generated toy corpus with no human speech.
> They exercise the research pipeline and web app. Real-speech evaluation requires the ASVspoof dataset and
> pretrained WavLM weights under their own terms. See the `asvspoof2019` profile below.

See [Upgrade delivery](reports/upgrade-delivery.md), [Architecture](docs/architecture.md),
[API v1](docs/api-v1.md), and [Deployment](docs/deployment.md). The earlier release is covered by [Application verification](reports/fullstack-verification.md) for the end-to-end checks and
[Rubric verification](reports/rubric-verification.md) for the three-seed toy benchmark.

## Quick start

Use Python 3.12 or 3.13, Node.js 22, FFmpeg and libsndfile. Run these commands from the project root.

```bash
python -m venv .venv
source .venv/bin/activate
make install                 # install the pinned dependencies and the vf CLI
make serve                   # API on port 8000 with the bundled checkpoints and embedded worker
```

Run `make web` in a second terminal, then open `http://localhost:3000`. The web server forwards `/api/v1` requests to the API. To use a different backend port, set `API_PORT` to the same value for `make serve`
and `make web`. Set `VF_API_BASE` at build time when building the web app directly for a different backend.

With the virtual environment active, `make test` runs the Python suite and `make demo-e2e` generates the toy
corpus if it is absent and sends three sample clips through the running API. `make reproduce-toy` retrains the
toy models and regenerates `reports/results/toy/headline.md`.

The upload page starts with all registered models selected. Choose individual models before submitting to run a
subset. By default the server deletes audio after analysis. Choose a retention window on the upload page to use
the robustness lab. The analysis dashboard reads recording availability from the API. Deleting a recording from
the dashboard also clears its local playback copy. The workspace lets the originating browser session reopen results and export reports. Privacy settings end that session and schedule its data for deletion.

To run the Docker stack, set `VF_ENCRYPTION_KEY` as shown in `docker-compose.yml` and run `make docker-up`.
The migration service upgrades PostgreSQL before the API and worker run. The images use the bundled toy registry and checkpoints from the project directory.

Real data (after downloading ASVspoof 2019 LA, see `data/README.md`):

```bash
vf -c configs/data/asvspoof2019_la.yaml build-manifest asvspoof2019_la --root data/raw/LA \
   --out data/manifests/asvspoof2019_la.parquet --workers 8
make reproduce               # = vf reproduce --profile asvspoof2019  (official partitions, 5 seeds, real WavLM)
```

## Original toy-corpus measurements (2 CPUs, no GPU)

- `vf reproduce --profile toy` ran from an empty state in about 26 minutes; a second independent run reproduced
  every table to the last digit (deterministic CPU training, identical split hashes).
- Demo API with three toy models: a clear-genuine, a clear-synthetic and an ambiguous clip came back as
  likely genuine / likely synthetic / inconclusive; 24 concurrent uploads at concurrency 8 finished in 4.6 s.
  Robustness lab finding on toy: MP3 at 32 kbps pushed the genuine clip from P(synth) 0.17 to 0.98, the
  "compression read as synthesis" failure mode the literature also reports.
- These original measurements excluded Docker builds, real-speech evaluation, and pretrained WavLM. Run records
  show `code_commit: nogit` until the repository has its first commit.

The `runs/` folder in the release archive ships only the three seed-1 toy checkpoints listed in `models/registry.yaml` so `make serve`
works immediately; `make reproduce-toy` regenerates everything.

## What is where

```
configs/            base.yaml (Part D starting config) + data/ models/ experiments/ (EXP-001..EXP-020)
data/               license_log.yaml, README (download + manifest commands); manifests and split files only
src/vf/data/        manifest schema + validator, builders (LA19, 2021, ITW, MLAAD, WaveFake, toy), integrity,
                    dedup (PCM hash + fingerprint), splits (official / speaker / unseen_gen / external), leakage,
                    class-symmetry audit + shortcut probe, TestGuard (locked test), datasets / caches
src/vf/audio/       SoundFile I/O, true resampling, quality flags, amplitude policy, segmentation with offsets,
                    label-free augmenter, codecs (MP3 / Opus / GSM / G.711), single preprocessing pipeline
src/vf/features/    MFCC, LFCC, CQCC, log-mel; cache keyed by config hash + PCM hash
src/vf/models/      classical (LR / RF / SVM), spectrogram CNN, LFCC-LCNN (MFM), RawNet2 (extension), WavLM
                    (frozen head, layer study, fine-tuning groups), fusion (concat / gated / attention, late,
                    modality dropout, alignment check), cost profiling
src/vf/train/       AdamW + CE harness, early stopping on validation EER, AMP, imbalance handling, experiment runner
src/vf/eval/        EER / AUC / F1 / ECE, t-DCF, bootstrap + paired tests + seed stats, temperature scaling,
                    three-state abstention + coverage-risk, OOD, robustness suite, locked evaluation, report tables
src/vf/xai/         segment timeline (max / smoothed / consistency), IG (two baselines), Grad-CAM, occlusion,
                    randomised-weights and deletion sanity checks, caveat text
src/vf/serve/       FastAPI app, Pydantic schemas, DB entities, encrypted storage, queue worker, retention sweeper
web/                Next.js + TypeScript + Tailwind: landing, upload, dashboard, WaveSurfer visualiser,
                    model comparison, robustness lab, persistent disclaimer
reports/            protocol.md, literature.md, lcnn_deviations.md, rubric_scorecard.md, risk_register.md,
                    go_no_go.md, templates/, audit/, registry/ (experiment log), locked/ (test access log), results/
tests/              unit, leakage, integration and API contract tests
```

## Guarantees enforced in code (not just in docs)

- Hyperparameters, checkpoints, temperature, abstention bands, late-fusion weights and OOD thresholds can only be
  fitted on non-protected splits; passing `test` or `external` raises (`vf.data.guard`).
- Test evaluation requires `VF_LOCKED_EVAL=1`, is appended to `reports/locked/access_log.jsonl`, and repeating it
  for the same checkpoint and split hash is refused unless a reason is logged.
- Split files carry a SHA-256 over (audio_id, split, fold) that is re-verified every time a split is loaded.
- The augmenter has no label argument; `same_for_both_classes: false` is rejected by the config validator.
- Evaluation datasets refuse an augmenter (clean evaluation track).
- Every run records seed, split hash, preprocessing version, config hash, commit, hardware and checkpoint hash.
- API responses use the three neutral states only and always carry the disclaimer; logs never contain request
  bodies; stored audio is encrypted and never served back.

## Rubric self-assessment

See `reports/rubric_scorecard.md` (honest scores, including what is capped until real data is run).
