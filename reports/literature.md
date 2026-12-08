# Literature notes and gap check (weeks 1-2, tasks 1-2)

Checked by web search on 2026-11-13. "Verified" means the claim was read in the cited source during that
search; everything else is marked as recalled and must be checked before it appears in the report (rule 10).

## Claim table

| Claim | Source | Dataset | Metric | Relevance | Status |
|---|---|---|---|---|---|
| LA 2019 has 17 TTS/VC systems; train/dev use A01-A06, eval A07-A19; A16 and A19 reuse the A04 and A06 algorithms | Wang et al., CSL 2020 ([arXiv 1911.01601](https://arxiv.org/pdf/1911.01601)) | ASVspoof 2019 LA | - | unseen-attack protocol, family map | verified |
| ASVspoof 2019 is released under ODC-By for academic and commercial use | same | - | - | licence log | verified |
| LA 2019 waveform generators per attack (WaveNet, WORLD, concatenation, STRAIGHT, MFCC vocoder, spectral / waveform filtering) | [arXiv 2309.11827](https://arxiv.org/pdf/2309.11827) Table I; [arXiv 2004.06422](https://arxiv.org/pdf/2004.06422) Table 3; [arXiv 1907.12908](https://arxiv.org/pdf/1907.12908) | LA 2019 | - | generator families | verified for most ids; A08-A11 from one grouping only (flagged in config) |
| ASVspoof 2021 provides no new training data; CMs train on 2019 LA train and tune on 2019 LA dev | [arXiv 2210.02437](https://arxiv.org/pdf/2210.02437) | 2021 LA/DF | - | official protocol | verified |
| 2021 baselines: B1 CQCC-GMM (12 bins/octave, resampling period 16), B2 LFCC-GMM, B3 LFCC-LCNN (LFCC 20 ms / 10 ms, LCNN + LSTM + average pooling), B4 RawNet2; no augmentation | [arXiv 2109.00537](https://arxiv.org/pdf/2109.00537) Sec. 4.2 | 2021 | EER, min t-DCF | CQCC defaults, LCNN reproduction | verified |
| Same CM architecture varies significantly across random seeds; multiple runs recommended | Wang & Yamagishi 2021 ([arXiv 2103.11326](https://arxiv.org/pdf/2103.11326v2.pdf)) | LA 2019 | EER | rule 5 (multi-seed) | verified |
| Leading/trailing silence duration predicts the LA 2019 label; trimming silence raises EER of standard models | Mueller et al., ASVspoof 2021 workshop ([arXiv 2106.12914](https://arxiv.org/pdf/2106.12914)) | LA 2019 / 2021 | EER | class-symmetry audit, shortcut probe | verified |
| Fusing SSL (wav2vec 2.0 XLSR-53) with MFCC / LFCC / CQCC via concatenation, cross-attention and gating beats SSL-only on four benchmarks | El Kheir et al. 2025 ([arXiv 2507.20417](https://arxiv.org/pdf/2507.20417)) | LA19, DF21, ITW, ASVspoof 5 | EER | fusion novelty | verified |
| Multi-view study fusing hand-crafted features (incl. LFCC, CQT) with wav2vec 2.0, HuBERT and WavLM features | [arXiv 2403.01960](https://arxiv.org/html/2403.01960v1) | ADD | EER | fusion novelty (WavLM + LFCC family) | verified (abstract level) |
| Causal / faithfulness analysis of when handcrafted cues help SSL anti-spoofing | [arXiv 2607.04314](https://arxiv.org/pdf/2607.04314) | 2019/2021/ASVspoof 5 | EER | fusion analysis design | verified (abstract level) |
| Cyclostationary features complement SSL embeddings | Hanilci, Sahidullah, Kinnunen 2026 ([arXiv 2603.03921](https://arxiv.org/pdf/2603.03921)) | LA19, DF21, ASVspoof 5 | EER | related fusion | verified (abstract level) |
| WavLM-based CM back-ends | [arXiv 2409.05032](https://arxiv.org/pdf/2409.05032); [arXiv 2312.08089](https://arxiv.org/abs/2312.08089) | ASVspoof 5; LA19/21 | EER | WavLM branch | verified (abstract level) |
| Integrated Gradients on time-aligned WavLM representations; detectors with similar EER rely on different cues; all share a vulnerability to heavy compression | Stanek et al., Interspeech 2026 ([arXiv 2606.10912](https://arxiv.org/pdf/2606.10912)) | ASVspoof 5 | EER | XAI design, compression robustness | verified (abstract level) |
| Grad-CAM for partial-spoof CMs; phoneme-level Grad-CAM for SSL+CNN detectors | [arXiv 2406.02483](https://arxiv.org/html/2406.02483v1); Taylor et al. 2026 (arXiv 2607.08586) | PartialSpoof; ASVspoof 5 | - | Grad-CAM baseline | verified (abstract level) |
| MLAAD: CC-BY-NC-4.0, fake-only, `meta.csv` pipe-separated columns | [HF dataset card](https://huggingface.co/datasets/mueller91/MLAAD) | MLAAD | - | builder, licence | verified |
| In-the-Wild: 58 public figures, 20.7 h bona fide / 17.2 h spoof; licence stated as Apache-2.0 on the project page and CC-BY-SA-4.0 on an HF copy | [project page](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild); [HF copy](https://huggingface.co/datasets/Alex1609/In-The-Wild/blob/main/README.md) | ITW | - | licence conflict | verified (conflict) |
| LCNN layer widths and BLSTM head of the NII B3 implementation | NII project-NN-Pytorch-scripts | - | - | LCNN reproduction | **recalled, verify** |
| Haitsma-Kalker fingerprint, BER threshold 0.35 | Haitsma & Kalker, ISMIR 2002 | music | BER | near-duplicate detection | **recalled, verify** |
| WavLM base+ checkpoint licence | HF model card | - | - | model registry | **not checked (HF unreachable from build machine)** |

## Gap check: what is and is not novel

Fusing handcrafted spectral features with self-supervised representations for spoofing detection is **not
novel**. El Kheir et al. (2025) fuse MFCC, LFCC and CQCC with wav2vec 2.0 XLSR-53 using concatenation,
cross-attention and gating and report gains over SSL-only systems on LA 2019, DF 2021, In-the-Wild and
ASVspoof 5; a 2024 multi-view study already combined LFCC-type features with WavLM, wav2vec 2.0 and HuBERT; a 2026
analysis asks when and why handcrafted cues help SSL front ends. Explainability of SSL-based detectors with
Integrated Gradients and Grad-CAM has also been published (2024-2026). This project therefore should not claim a
new architecture. What these searches did not surface, and what this project can contribute, is a *controlled
evaluation*: LFCC-LCNN and frozen WavLM compared on identical speaker-grouped splits with leakage checks, multi-seed
statistics, several held-out generator-family rotations, robustness under a fixed transform suite, and calibrated
three-state abstention with coverage and risk, including an honest negative result if fusion does not help.
I could not confirm whether exactly this combination has been reported; to check, search Google Scholar and the
ISCA archive (Interspeech 2024-2026, ASVspoof 5 workshop) for "LFCC" + "WavLM" + "fusion" + "spoof", and read the
citing papers of El Kheir et al. 2025.
