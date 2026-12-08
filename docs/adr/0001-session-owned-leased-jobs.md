# ADR 0001 — Anonymous ownership and database leases

**Status** Accepted for the procedural demo.

The cookie-based session keeps authentication outside URLs and browser storage. Session state stays server-side, expiry is independently enforceable, and object identifiers remain safe to copy within a user's own authorized workspace. The same-origin web proxy carries the cookie through upload, polling and report requests.

Using PostgreSQL for leases lets admission, ownership and result commits share the same relational system. This also makes recovery and retry state inspectable without introducing a separate message broker. Lease expiration can cause a job to compute twice. A fenced result commit prevents the older lease from publishing after a newer claim. SQLite serializes writes and supports local developer use. PostgreSQL is the multi-worker deployment target.

Older installations did not record anonymous ownership for all rows. Migration preserves the records and keeps rows without owners inaccessible. Legacy queued work is marked interrupted because it had no reproducible lease or job specification. Operators should review local retention and authorized backup policies when migrating an existing installation.
