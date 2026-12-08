# Deploy and restore the procedural demo

Use the pinned dependencies, a private PostgreSQL network, and persistent encrypted storage. Run the API and worker under unprivileged accounts. On internet-facing systems terminate HTTPS in a reverse proxy, set the exact frontend origin in `VF_ALLOWED_ORIGINS`, set `VF_SECURE_COOKIES=1`, and apply ingress connection and rate limits. Disable request path and body logging at the proxy. Store the same `VF_ENCRYPTION_KEY` in the API and worker secret stores. Confirm a sustained-worker health signal in your deployment in addition to API readiness.

## Local deployment

```bash
python -m venv .venv
source .venv/bin/activate
make install
make serve
```

Run `make web` in a separate terminal and open `http://localhost:3000`. The local demo can use an embedded worker with SQLite. Its generated encryption key lasts for the process lifetime. Set a stable key before retaining audio across local restarts.

## PostgreSQL deployment rehearsal

Use a test cluster with authorized synthetic inputs. Keep backups and credentials outside the source tree.

```bash
export VF_PROFILE=demo VF_EMBEDDED_WORKER=0 VF_AUTO_MIGRATE=0
export VF_DATABASE_URL='postgresql+psycopg://vf@localhost:5432/vf'
export VF_STORAGE_DIR=./var/audio
read -rsp 'Fernet key: ' VF_ENCRYPTION_KEY
export VF_ENCRYPTION_KEY
vf migrate
vf worker --poll 0.5
```

In another terminal with the same service settings start `vf serve --port 8000`. For the local Compose rehearsal set the key in your shell, run `docker compose config -q`, then run `docker compose up --build`. The migration service upgrades the database before API and worker startup. Endpoints `/v1/health` and `/v1/ready` expose liveness and prerequisites. The API readiness check covers database connectivity, models, decoder binaries and storage availability. It does not independently verify queue-worker heartbeats.

## Upgrade and rollback

1. Stop public intake and let running jobs drain. Stop the API and worker. Record the app commit, model hashes and migration revision.
2. Snapshot the PostgreSQL database and encrypted storage as a pair. Keep the encryption key separately under the operator's secret policy.
3. Run `vf migrate` on a restored staging copy first. Verify a fresh session through consent, upload, analysis, report and deletion.
4. Upgrade the services together and review queue age, errors and storage growth.
5. To roll back, stop these services, restore the pre-upgrade database and its corresponding encrypted storage, then start the prior app and registry. Revision 0002 intentionally refuses an in-place downgrade that would discard job and ownership state.

For key rotation, configure the new key as the primary and pass old required keys in `VF_PREVIOUS_ENCRYPTION_KEYS`. New uploads use the primary. Drain or expire old retained uploads before retiring the old key. Database-only backups contain private metadata even when the raw recordings are stored separately.
