---
title: VoiceForensics
emoji: 🎙️
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
license: mit
short_description: Research tool that estimates whether speech is synthetic
---

# VoiceForensics

Upload a short speech recording (1 second to 2 minutes, up to 20 MB) and VoiceForensics estimates whether
the voice is real or computer-generated (text-to-speech or voice conversion).

**Open the app at its own address, https://nirney05-voiceforensics.hf.space.** It does not work inside the
Hugging Face page frame, because its session cookie is limited to its own site.

## Read this first: it makes mistakes

This is a research model, not a reliable deepfake detector. Do not use its result as proof of anything.

Measured on In-the-Wild, a public set of 30,914 real-world clips from 54 speakers that the model never
trained on (mean of 3 training seeds, fusion model):

| | |
|---|---|
| Equal error rate | about 21 % |
| Real voices called synthetic | about 28 % |
| Synthetic voices called real | about 15 % |

On the ASVspoof 2019 LA test set, which matches its training data, the error rate is much lower (about 6.5 %
EER for the model trained on clean audio). Real phone calls, noisy rooms, music and new voice generators are
where it fails most.

## What it runs

- **Fusion model** (decides): hand-made spectral features combined with WavLM features, trained on
  ASVspoof 2019 LA with simulated echo and noise.
- **WavLM model** (second opinion): a small classifier on frozen WavLM Base+ features, trained the same way.

Everything runs on CPU, so one clip takes from a few seconds to about a minute. After a period with no
visitors the Space goes to sleep, and the first visit afterwards takes about a minute to start.

## Privacy

Uploaded audio is encrypted while it waits, deleted as soon as it has been analysed, and never used for
training. There are no accounts; a temporary session cookie keeps your results apart from other visitors'.
The Space restarts from scratch when it sleeps or is updated, so nothing is kept.

## Credits and licences

- Code: MIT licence, see `LICENSE`.
- Training data: ASVspoof 2019 (Wang et al., 2020), Open Data Commons Attribution Licence (ODC-By 1.0).
  No audio from it is included here.
- Evaluation data: In-the-Wild (Müller et al., 2022, "Does Audio Deepfake Detection Generalize?"),
  CC BY-SA 4.0. Used only for testing; no audio from it is included here.
- WavLM Base+ (Chen et al., 2022), `microsoft/wavlm-base-plus` on Hugging Face.
