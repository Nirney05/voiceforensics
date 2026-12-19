# VoiceForensics API v1

The frontend uses the `/api/v1` Next.js proxy. Direct API calls use `/v1`. Visit `/docs` on the FastAPI service for the OpenAPI reference. Unversioned endpoints remain as compatibility aliases and use the current ownership requirements.

```bash
api=http://127.0.0.1:8000/v1
cookie_jar=$(mktemp)
curl -fsS -c "$cookie_jar" -X POST "$api/session"
curl -fsS -b "$cookie_jar" -c "$cookie_jar" \
  -F 'file=@web/public/procedural-sample.wav' \
  -F 'consent=true' -F 'retention_hours=0' "$api/audio/upload"
```

Send the returned `audio_id` to `POST /v1/analysis/run` with the session cookie. Use the same `Idempotency-Key` when retrying the same job configuration. Poll `GET /v1/analysis/{analysis_id}`, and open `GET /v1/analysis/{analysis_id}/segments` and `GET /v1/analyses/{analysis_id}/report` after completion. Session history is paginated through `GET /v1/analyses?offset=0&limit=20`. Use `POST /v1/jobs/{job_id}/cancel` for active work and `POST /v1/jobs/{job_id}/retry` for eligible retained jobs that exhausted storage or worker retries.

Errors provide `code`, `message`, `request_id`, `retryable` and optional safe field details. An unknown or nonowned resource returns 404. A missing session returns 401. A disappeared recording returns 410. A terminal job can be complete, failed, cancelled or expired. The report intentionally omits the recording identifier and carries model bundle hashes, policy, scope, measurement values and a research caveat.

`DELETE /v1/audio/{audio_id}` clears the recording. Pass `purge_results=true` to remove the recording and all its derived rows. `DELETE /v1/analyses/{analysis_id}` removes a specific terminal analysis and its timeline. `DELETE /v1/session` revokes the cookie and schedules the session's data for deletion.
