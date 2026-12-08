# VoiceForensics service architecture

```mermaid
flowchart LR
  Browser -->|Same-origin /api/v1| Next[Next.js workstation]
  Next --> API[FastAPI]
  API --> PG[(PostgreSQL)]
  API --> Store[(Encrypted temporary audio)]
  Worker[Inference worker] --> PG
  Worker --> Store
  Worker --> Models[Operator-pinned model bundles]
```

The frontend retains the selected audio in memory for playback. The API stores consent, ownership and expiry metadata in PostgreSQL and encrypts the upload in the storage directory. Database and object storage credentials stay on the server. The `vf_session` cookie contains an opaque random token and the database only stores its digest. Analysis history, timelines, robustness results, mutation and reports are scoped to session ownership.

A submitted job records the model bundle hashes, policy version and source duration. PostgreSQL uses `FOR UPDATE SKIP LOCKED` during admission to a worker lease. The worker renews its lease while processing and writes results, segments and terminal state in one database transaction, fenced by the active lease token. Expired leases can be reclaimed up to three attempts. Cancellation, expiry and fencing prevent a stale worker from publishing a result. Inference already running in a process can continue computing until it returns.

The HTTP layer bounds request bytes before form parsing, checks request origin on mutations, handles declared files with restricted FFmpeg/FFprobe demuxers and logs request IDs, HTTP methods and statuses. Source audio, cookie content, private paths and model scores are excluded from application access logs. The upload path validates decodability and computes input quality. The worker independently decodes the stored bytes through the same bounded decoder. Model evaluation and serving share the configured preprocessing and calibrated scoring implementations.

The service starts in the procedural `demo` profile. `research` and `approved` require HTTPS cookies, explicit model registry scope, pinned artifact hashes and a separate worker. The approved profile also checks that an approval reference and matching validation-calibrated OOD artifact are present. The demo returns an unavailable domain state because its bundled registry has no serving OOD artifact. Only the operator should write the registry, checkpoints or storage directory. Classical checkpoints use Joblib and must come from a trusted source.

Audio-only deletion retains the analysis. Deleting a result removes its analysis and segment rows. Ending a session revokes access immediately and schedules deletion of that session's recordings and derived data. Retention sweeps and orphan cleanup run in the worker. Offline backups follow the deployment's separate retention controls.
