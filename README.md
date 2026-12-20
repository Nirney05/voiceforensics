# VoiceForensics

**Is that voice real?** VoiceForensics scores a recording for signs of synthetic speech (text-to-speech or voice
conversion). It answers *likely genuine*, *likely synthetic* or *inconclusive*, and shows how it got there.

![Home page, with a spectrogram of the bundled sample](reports/figures/ui/landing.png)

> **Project status.** The models are trained and tested on real speech (ASVspoof 2019 LA). The best one, Fusion, has a
> **6.5% error** on the locked test set. On recordings from outside that dataset the error is much higher, about
> **18 to 23%**, so treat every answer as a hint, not proof. The models bundled in this repository are small demo models
> that learned from generated test sounds; the real-speech models are not included.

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

## Results

The error is the equal error rate (EER): lower is better, and guessing scores 50%. Neural results are the mean of three
training runs.

**Locked test set.** ASVspoof 2019 LA, 71,237 clips, 13 synthesis methods that never appeared in training:

| Model | Test EER |
|---|---|
| **Fusion (LCNN + WavLM)**, chosen on development data before any test access | **6.5%** |
| WavLM (frozen) + MLP | 7.2% |
| LFCC-LCNN | 17.7% |
| LFCC-LCNN + augmentation (one run) | 18.1% |
| Logistic regression on LFCC (one run) | 28.4% |

**Recordings from outside the training data.** In-the-Wild, 30,914 clips, 54 speakers, tested once. The "robust" models
were also trained with simulated echo and noise:

| Model | EER | Genuine called synthetic | Synthetic called genuine |
|---|---|---|---|
| Fusion | 23.0% | 82.0% | 1.2% |
| Fusion, robust | 21.1% | 27.8% | 15.1% |
| WavLM | 18.6% | 67.8% | 0.5% |
| WavLM, robust | 17.6% | 24.5% | 12.1% |

The last two columns use a fixed cut-off of 0.5.

What this shows:

- Results on one benchmark don't carry over to other recordings. This is the project's main limitation.
- Robust training balanced the two kinds of mistake, but its gain in EER is too small to be sure of.
- Fusion won on ASVspoof, while WavLM alone did better on In-the-Wild.
- On ASVspoof, Fusion's weak points are attack A10 (24% EER), strong echo (22 to 34%) and very loud noise (22 to 26%).

Full tables: [ASVspoof 2019 LA](reports/results/asvspoof2019-laptop/headline.md) ·
[In-the-Wild](reports/v3/in_the_wild.csv) · [echo and noise, development set](reports/v3/robust_dev.csv)

The [generated-sound benchmark](reports/results/toy/headline.md) on the app's Research page only checks that the pipeline
works. `make reproduce-toy` regenerates it.

## Train on real speech

The datasets and real-speech models aren't included. [data/README.md](data/README.md) explains how to download and
prepare the data. Then use one of these:

- `vf -c configs/data/asvspoof2019_la.yaml real-run --stage train`: the resumable run behind the results above, sized
  for a laptop GPU
- `make reproduce`: the full five-seed run

`scripts/run_app.sh` (Linux) starts the app with the robust models listed in `models/registry-app.yaml`. It needs those
trained models in `runs/research/`, so it won't work from a fresh download.

ASVspoof 2019 predates current voice cloning, so good results on it don't prove that modern fakes are detected.

## What is where

```
configs/            base.yaml (Part D starting config) + data/ models/ experiments/ (EXP-001..EXP-022)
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
