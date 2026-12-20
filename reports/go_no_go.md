# Final go / no-go checklist (Part D)

Updated 2026-12-20, after the ASVspoof 2019 LA and In-the-Wild evaluations.

- [x] Sources, licences and labels documented (`data/license_log.yaml`; WaveFake licence still unverified)
- [x] Splits reproducible; leakage checks pass (`vf check-leakage`, CI job, split hashes)
- [x] One classical and one deep baseline working (SVM/LR/RF on MFCC/LFCC/CQCC; CNN; LFCC-LCNN)
- [x] Fusion compared with each branch (ablation A-E with paired tests) - toy corpus; on ASVspoof 2019 LA, fusion
      is compared with WavLM by paired bootstrap (`reports/results/asvspoof2019-laptop/headline.md`)
- [x] Unseen-generator evaluation done where data permits (4 rotations on toy)
- [x] Noise and compression results reported (robustness matrix)
- [x] EER and protocol metrics reported, not accuracy alone (min t-DCF code ready, needs LA 2019 ASV scores)
- [x] Confidence calibrated or labelled uncalibrated (temperature scaling; ECE before / after)
- [x] Interface states outputs are estimates, not proof (persistent banner, API disclaimer field, tests)
- [ ] Report covers limitations, ethics and reproducibility (template in `reports/templates/report.md`; still to be written)

**Go / no-go: NO-GO for any claim about real-world detection.** The ASVspoof profile has now been run with
pretrained WavLM (fusion test EER 6.48 %), but EER on In-the-Wild is 17.6 to 23.0 % (`reports/v3/in_the_wild.csv`),
which is too high for such a claim.
