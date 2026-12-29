Workers restarted and verified on 2026-12-13.

Running workers: 11; assigned optimizer cores: 102.
Frozen author query VAE replicas healthy from all four hosts: 48/48.
Private PostgreSQL slots healthy: 20/20. Shared peptide services restored: 4/4.
Query cohort 1: 50/50 complete; first shared training complete.
Query cohort 2: 37/50 complete; 11 resumed; two held.

CEB_2A34 and CEB_8A237 remain held because the host disappeared with SQL calls in flight, without durable outcome receipts or matching completion evidence in PostgreSQL logs. No queries were blindly replayed and no outcomes were fabricated. Their pending state, SQL markers, stale claims, and logs are preserved under held/.

All 87 previously completed task receipts retain their hashes. All 50 valid completions are still required before shared training. Details: verified_restart.json, resumable_audit.json, released.json, and each host preflight/live receipt.

Update: both previously held tasks were explicitly remeasured once on 2026-12-13 and resumed from saved state. The original interrupted outcomes remain unknown and archived. CEB_2A34 recorded a temporary-file resource error; CEB_8A237 recorded a timeout with the normal 50-second limit. These are new attempt-2 measurements, not recovered original outcomes. Both workers were verified alive and consuming subsequent work. See remeasure/verified_resumed.json.
