# VoiceForensics

**Is that voice real?** VoiceForensics scores a recording for signs of synthetic speech (text-to-speech or voice
conversion). It answers *likely genuine*, *likely synthetic* or *inconclusive*, and shows how it got there.

![Home page, with a spectrogram of the bundled sample](reports/figures/ui/landing.png)

> **Project status.** The models in this repository learned from computer-generated test sounds, not human voices.
> They show that the pipeline and app work, so don't rely on them for real recordings. Training on real speech
> (ASVspoof 2019 LA) is prepared, and **those results are still to come**.

Created and led by **[Nirney](https://github.com/Nirney05)**.

It cannot prove authenticity, identify speakers, or serve as legal evidence on its own.

## What it does

- **Compares several models** and shows where they agree. It answers "inconclusive" when the main score is borderline
  or the models clearly contradict each other.
- **Shows the score through the recording**, lined up with the waveform and spectrogram.
- **Stress tests a result** by adding noise, echo, compression or phone-line processing to see if the answer holds.
- **Protects recordings.** Audio is encrypted while stored and deleted after analysis by default.
- **Keeps the research honest.** Test data is locked, every use of it is logged, and splits are checked for leakage.

![Result page with the answer, reasons, score and audio timeline](reports/figures/ui/dashboard.png)

**Built with** Python, PyTorch, scikit-learn, FastAPI, Next.js, TypeScript and Tailwind CSS.

## Run it on Windows

Install the tools once, then open a new PowerShell window:

```powershell
winget install Git.Git astral-sh.uv OpenJS.NodeJS.LTS Gyan.FFmpeg
```

Download the project, install it and start it:

```powershell
git clone https://github.com/Nirney05/voiceforensics.git
cd voiceforensics
powershell -ExecutionPolicy Bypass -File .\dev.ps1 install
powershell -ExecutionPolicy Bypass -File .\dev.ps1 demo
```

The last command opens two windows, one for the API and one for the website. When both are ready, open
http://localhost:3000 and choose **Analyze sample**. Use `test` or `lint` in place of `demo` to run the checks.

## Run it on Linux or macOS

You need Python 3.12 or 3.13, Node.js 22, FFmpeg and libsndfile.

```bash
git clone https://github.com/Nirney05/voiceforensics.git
cd voiceforensics
python -m venv .venv
source .venv/bin/activate
make install
make serve      # API on port 8000
```

Run `make web` in a second terminal, then open http://localhost:3000. `make test` runs the Python tests.
For Docker, PostgreSQL and other settings, see [Deployment](docs/deployment.md).

## Results so far

These are results on **generated test sounds only**, with a 32-clip test set and three training runs per model. The best
model had a 12.5% equal error rate and the worst 43.8%, where guessing scores 50%. Combining models didn't give a
clear improvement. See the [full tables](reports/results/toy/headline.md), or the Research page in the app.

`make reproduce-toy` retrains these models and regenerates the tables.

## Real speech

The ASVspoof 2019 LA dataset isn't included. [data/README.md](data/README.md) explains how to download and prepare it.
Two ways to train on it are set up:

- `vf real-run`: a smaller, resumable run sized for a laptop GPU
- `make reproduce`: the full five-seed run

ASVspoof 2019 predates current voice cloning, so good results on it won't prove that modern fakes are detected.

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
web/                Next.js + TypeScript + Tailwind: home, upload, results with audio timeline, model comparison,
                    stress test, history, research results and privacy controls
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

## Team

- **[Nirney](https://github.com/Nirney05)**: creator and project lead

## More detail

[Architecture](docs/architecture.md) · [API](docs/api-v1.md) · [Deployment](docs/deployment.md) ·
[Research protocol](reports/protocol.md) · [Release checklist](reports/go_no_go.md) ·
[Self-assessment](reports/rubric_scorecard.md)

Dataset licenses are listed in [data/license_log.yaml](data/license_log.yaml).
