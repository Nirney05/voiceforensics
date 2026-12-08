# VoiceForensics upgrade progress

The preserved baseline is Git commit `59571d22ebd2132e1bc03bad55b26203dfee16b1`. The updated implementation is on the `upgrade` branch.

- Baseline audit and priorities are in [the upgrade audit](docs/upgrade-audit.md).
- Code and migration decisions are in [the architecture document](docs/architecture.md), [ADR 0001](docs/adr/0001-session-owned-leased-jobs.md), and [the deployment guide](docs/deployment.md).
- Demo users have a workspace, recording retention controls, backend-derived analysis and robustness views, and authorized JSON export.
- Official speech validation is blocked until ASVspoof 2019 LA audio, protocols and official scoring inputs are available under the required terms. The application profile is procedural demo.
- The scoped release record, checked gates, measured results and continuation steps are in [VoiceForensics Upgrade Delivery](reports/upgrade-delivery.md).
