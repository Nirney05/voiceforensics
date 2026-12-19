# VoiceForensics upgrade audit

The starting point was the previously verified application archive `voiceforensics-fullstack.zip` with SHA-256 `861f260144ad3d5243542f8d5ef0f79b28a78a3f8dd5c4607f3da87b2d6d39a5`. The local Git baseline is `59571d22ebd2132e1bc03bad55b26203dfee16b1`. An isolated worktree kept that snapshot available for comparison.

| Area | Baseline observation | Upgrade priority |
|---|---|---|
| Research | Three-seed procedural benchmark and pretrained WavLM plumbing check recorded. Official ASVspoof media and scores were unavailable. | P0. Preserve the measured protocol, isolate research runs and prevent accidental promotion. |
| Data handling | Private results were addressable by resource identifier. Storage encryption existed, with no session ownership. | P0. Authorize every request, limit retained data and remove expired session data. |
| Jobs | The database queue had no worker fencing, lease recovery, expiry or idempotent start. | P0. Version the schema and bound work admission. |
| Upload | Format checks and size checks existed, with framework parsing before the file size limit. | P0. Bound the body before parsing and bound format-specific decoding. |
| Research interface | Upload, analysis, segment visualizer and robustness already used the real API. | P1. Connect private history, provenance, downloads, and privacy controls. |
| Infrastructure | Native PostgreSQL and browser verification existed. Earlier application image builds exceeded sandbox capacity. | P0. Recheck migration, restore, environment settings and container builds. |

The baseline passed Ruff, mypy and 101 Python tests in the Python 3.12 CPU environment. The earlier benchmark contains 42 model-seed rows, 270 robustness rows and four generator rotations. Its documented repeatability discrepancy between environments remains open.

The attached specification supplied the upgrade phases and acceptance criteria. Deployment decisions in this delivery apply to the existing authorized demo. Production model approval requires a separate review of the evidence and authorized use.
