# VoiceForensics Upgrade Delivery

## Executive summary

The upgrade delivers a session-owned audio research workstation, a versioned FastAPI contract and recoverable PostgreSQL jobs. The browser runs the real bundled inference pipeline, displays its timeline and domain status, and exports reports tied to checkpoint and policy versions. The procedural demo passed the full-stack rehearsal. Real-speech use and approved-model promotion remain **NO-GO** because official ASVspoof data and scoring inputs were unavailable.

The upgraded stack was verified using Next.js 16.5 standalone, FastAPI, a separate worker and PostgreSQL 16.2. The machine had a two-CPU quota with no GPU. The previous three-seed toy benchmark is preserved and explicitly labelled. No fresh claim about speech detection accuracy was made.

## Changed files and architecture decisions

| Files | Change | Migration or rollback |
|---|---|---|
| `src/vf/serve/{app,auth,http,validation}.py` | Owned v1 resources, secure session cookie configuration, origin checks, upload bounds and safe errors. | Compatibility routes use the same ownership rules. Older ownerless data is quarantined. |
| `src/vf/serve/{db,worker,jobs,storage}.py` and `migrations/` | Alembic, worker fencing, idempotency, cancellation, retry rules, encrypted writes, retention and expiry. | Upgrade with `vf migrate`. Restore the paired database and storage snapshot to roll back. |
| `src/vf/serve/{runtime,domain,policy}.py`, `models/registry.yaml` | Versioned decision policy, immutable bundle checks and explicit unavailable OOD. | Roll back the registry and application together. Pending jobs require their captured bundle. |
| `src/vf/reproduce.py`, WavLM config and loader | Official partition preflight, pinned revision and separate real-research artifacts. | The validated demo registry remains available when real training is attempted. |
| `web/app/`, `web/components/`, `web/lib/contract.ts` | Responsive themed workstation, intake progress, private history, provenance, report export, privacy and benchmark views. | Regenerate types with `make api-contract`. |
| `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, `docs/` | Browser/PG CI job, container migration ordering and runbooks. | Use the documented paired restore. |

## Phase checklist

| Gate | Status | Evidence and remaining work |
|---|---|---|
| G0 baseline | PASS | Preserved baseline Git commit, audit, 101 passing baseline tests and known repeatability discrepancy. |
| G1 data validity | BLOCKED | Procedural split/leakage evidence and official partition preflight. Official audio, protocols and scoring assets are absent. |
| G2 preprocessing | PARTIAL | Bounded format-specific decoding, shared preprocessing, three accepted formats, duration boundary tests and a 20,971,516-byte upload through the web proxy. Diverse hostile parser fixtures and sandbox limits beyond the current subprocess controls remain. |
| G3 models and benchmark | BLOCKED | Existing procedural runs and previously verified immutable WavLM encoder. Official training and scoring are still required. |
| G4 decision policy | PARTIAL | Validated calibration metadata, explicit domain state, checksum-bound OOD loader and fixture-driven abstention. Needed deployment-domain coverage-risk and OOD evidence is absent. |
| G5 explainability | PARTIAL | Real windows, synchronized playhead, local spectrogram, occlusion caveats and historical sanity checks. Evidence on real speech and attribution export coverage remain incomplete. |
| G6 API and jobs | PARTIAL | PostgreSQL owner isolation, idempotency, cancellation, lease reclamation, stale-writer fencing, deletion and schema restore. The recovery rehearsal used an abandoned lease and did not kill an actively computing production worker. |
| G7 workstation | PARTIAL | Chromium desktop and 390 px checks covered the core workflow, status, playback, reload, exports and deletion. Manual screen-reader review, sustained reconnect and the remaining advanced plot controls are pending. |
| G8 privacy and security | PARTIAL | Scoped object access, strict cookies, audited npm production dependencies and private data deletion. Network-level abuse protection, independent audit and backups require operator review. |
| G9 infrastructure | PARTIAL | Native PostgreSQL stack, migration, database restore and validated Compose configuration. A fresh web container build installed its packages and reached Next.js compilation, where the vfs storage driver exhausted disk. The complete API/worker container deployment and production rollback rehearsal remain open. |
| G10 quality gates | PARTIAL | Local static checks, Python tests and real Chromium rehearsal pass. The new hosted workflow has been defined and has no hosted-run status in this delivery. |
| G11 release documentation | PARTIAL | Audit, architecture, API, deployment, rollback and gate notes are shipped. Official benchmark report and real-use approval remain blocked. |

## Commands executed

| Check | Outcome | Evidence |
|---|---|---|
| `ruff check src tests scripts`, `mypy`, `pytest -ra` | Passed locally | `verification/upgrade/backend.log` |
| `npm run lint`, `npm run typecheck`, `npm run build` | Passed locally | `verification/upgrade/web.log` |
| `python scripts/browser_smoke.py --base http://127.0.0.1:3002` | Passed against production Next.js, PostgreSQL and a separate worker | `verification/upgrade/browser.log` |
| PostgreSQL session and queue rehearsal | Passed | `verification/upgrade/postgresql-service.log` |
| `vf migrate`, `pg_dump`, `pg_restore` | Passed for PostgreSQL 16 and migration of a legacy SQLite schema | `verification/upgrade/migration-restore.log` |
| `docker compose config -q` and `npm audit --omit=dev --audit-level=high` | Passed. npm found zero known production dependency vulnerabilities at run time. | Development environment |
| `docker build web` | Failed with ENOSPC during Next.js compilation under the vfs storage driver | `verification/upgrade/docker-web-attempt.log` |
| `vf reproduce --profile asvspoof2019` | Stopped at missing official input check | `verification/upgrade/official-data-preflight.log` |

## Measured results

| Metric | Baseline | Updated | Scope |
|---|---|---|---|
| Python tests | 101 passed | 104 passed | Python 3.12 CPU |
| PostgreSQL load rehearsal | 32 completed across eight clients in the earlier application check | 24/24 completed across eight sessions in 18.44 s. Median 6.02 s, estimated p95 8.15 s. | Updated test used one model, short procedural clips and no attribution. The runs used different workloads. |
| Worker recovery | Earlier worker had no lease fencing | Abandoned lease recovered on attempt 2. Stale writer rejected, three segment rows committed. | One three-model job in PostgreSQL 16.2 |
| Benchmark | 42 model-seed rows, 270 robustness rows, four held-out generator rotations | Previously measured artifact carried forward. Further training was outside this verification run. | Procedural signals only. See `results/toy/headline.md`. |

## Security and privacy review

Tests checked unauthenticated access, two-session isolation for reads and writes, rejected foreign origins, hashed anonymous tokens, no raw recording returned from the API, authorized JSON export, zero-retention audio removal, explicit deletion and session revocation. The database purge across a revoked session removed recordings, analyses, robustness results and dependent segments. Native PostgreSQL dump/restore was rehearsed with synthetic verification data.

The worker cannot immediately interrupt model computation after cancellation, but the resulting write is fenced. Key retention and encrypted backup disposal depend on the operator. Classical model artifacts are loaded only from trusted operator-controlled bundles. Public ingress rate limiting and continuous worker health monitoring are deployment responsibilities. A procedural model score does not support real-speech, identity or legal conclusions.

## Reproduction and startup

From the release archive or checkout use Python 3.12, Node.js 22, FFmpeg and libsndfile.

```bash
python -m venv .venv
source .venv/bin/activate
make install
make serve
```

Run `make web` in a second terminal. Visit `http://localhost:3000` and select the procedural sample to run the intake and analysis workflows.

For the real-data track, first acquire the official ASVspoof 2019 LA audio, protocols and ASV scores under the applicable terms. Place the extracted LA data under `data/raw/LA`, as described in `data/README.md`. Retain sufficient scratch space for the extracted audio, checkpoints and cached embeddings.

```bash
vf reproduce --profile asvspoof2019
```

The command performs the manifest, leakage, audit, baseline and fusion flow on official partitions. Official scorer parity and validated real-domain performance must be confirmed before promotion. See `docs/deployment.md` for PostgreSQL startup, a migration rehearsal and paired rollback commands. The demo is the release profile.

## Limitations and blockers

- The available workspace did not contain the official speech corpus or scoring inputs. Pretrained WavLM was previously smoke-tested at revision `4c66d4806a428f2e922ccfa1a962776e232d487b`. The shipped serving models use procedural audio and include no external WavLM weights.
- The official scorer parity check, authorized external evaluation and real-domain OOD calibration are pending. The toy benchmark's largest earlier cross-environment EER difference was 18.75 percentage points for one LFCC-LCNN seed.
- Open release gaps include a full deployment with the API/worker images, production logging and ingress controls, manual assistive-technology review and a real evaluation report.

## Next actions

1. **P0 · Data and evaluation owner.** Acquire the named official inputs, verify licenses and inventory, run the documented five-seed flow and validate t-DCF with the official scoring tools. Freeze calibration and OOD on validation before opening the protected test set.
2. **P0 · Deployment owner.** Rehearse the complete Compose stack on a host with adequate container storage, test loss of a worker process during inference, restore paired snapshots, and verify origin policy, rate limits, key rotation and alerts.
3. **P1 · Product and accessibility reviewer.** Test the core flows with a screen reader, improve zoom and segment inspection, and verify reconnect and long-clip performance.
4. **P2 · Research owner.** Measure whether ensemble scoring and additional explanations improve error coverage on authorized real-speech partitions before adding them to default serving.
