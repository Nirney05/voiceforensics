# Final go / no-go checklist (Part D)

Status reflects the repository as delivered (toy corpus only, no real datasets downloaded).

- [x] Sources, licences and labels documented (`data/license_log.yaml`; WaveFake licence still unverified)
- [x] Splits reproducible; leakage checks pass (`vf check-leakage`, CI job, split hashes)
- [x] One classical and one deep baseline working (SVM/LR/RF on MFCC/LFCC/CQCC; CNN; LFCC-LCNN)
- [x] Fusion compared with each branch (ablation A-E with paired tests) - **toy only; real WavLM not yet run**
- [x] Unseen-generator evaluation done where data permits (4 rotations on toy)
- [x] Noise and compression results reported (robustness matrix)
- [x] EER and protocol metrics reported, not accuracy alone (min t-DCF code ready, needs LA 2019 ASV scores)
- [x] Confidence calibrated or labelled uncalibrated (temperature scaling; ECE before / after)
- [x] Interface states outputs are estimates, not proof (persistent banner, API disclaimer field, tests)
- [ ] Report covers limitations, ethics and reproducibility (template in `reports/templates/report.md`; to be written with real results)

**Go / no-go: NO-GO for any claim about real-world detection** until the ASVspoof profile is run with a pinned
pretrained WavLM. The engineering and protocol side is ready.
