# Risk register (Part D) with current status

| Risk | Mitigation | Status in this repo |
|---|---|---|
| Dataset access or licence | Check in week 1; keep approved alternatives; document provenance | `data/license_log.yaml`: 4 verified, WaveFake unverified, In-the-Wild licence conflict recorded |
| Leakage | Grouped splits, hashes, class-symmetry audit, locked tests | speaker+duplicate-cluster grouping, split hashes re-verified on load, `vf check-leakage` in CI, TestGuard + access log |
| GPU limits | Cache embeddings, freeze encoders, mixed precision, cloud GPU selectively | per-layer pooled WavLM cache, AMP on CUDA, feature cache keyed by config hash |
| Overfitting to known generators | Held-out families, external data | unseen-gen rotations (one per family), external split type that selection code refuses |
| Misleading confidence | Calibration, abstention, UI caveats | temperature scaling, three-state bands on validation, disclaimers in API schema + persistent UI banner |
| Scope creep | Minimum viable scope first; RawNet2 and attention fusion are extensions | RawNet2 and attention fusion implemented but not in the headline path |
| Privacy | Consented or public data, minimal retention, deletion controls | consent required, Fernet at rest, retention <= 24 h or ephemeral, DELETE endpoint, redacting log filter, audio never served back |
| Literature claims wrong (added) | Verify before writing | `reports/literature.md` marks verified vs recalled; generator-family map flags unverified ids |
| Pretrained weights unavailable offline (added) | Pin checkpoint id + revision; tiny random encoder only for plumbing | toy profile uses `tiny-random:0` and says so in every log and report |
