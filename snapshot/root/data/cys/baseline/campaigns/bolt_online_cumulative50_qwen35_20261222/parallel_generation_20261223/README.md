Warm-start generation migration, 2026-12-23

Eight local A800 80GB GPUs, four independent BF16 Qwen3.5-9B instances per GPU.
Workers 0-3 initially use the round1 query checkpoint; after their query work
finishes they unload it and load the round1 peptide checkpoint. Workers 4-31
use the round1 peptide checkpoint. Inference batch size is two per instance.
These are inference replicas, not 32 training jobs.

The old remote serial generators exited at a batch boundary after ROOT/STOP was
written. That file intentionally prevents accidental serial restarts; the new
workers use parallel_generation_20261223/STOP instead. Both old domain locks
were acquired exclusively during migration. New replicas hold shared domain
locks and exclusive per-task locks, so old and new generators cannot overlap.
Task journals and accepted starts are retained. Migration snapshots contain
SQLite backups of the previously incomplete tasks and the prior identities.
Both model weight hashes were verified before launch.

Query uses the original shared30 starts plus20 additional starts. Model
sampling is limited to200 attempts per task from the beginning of its existing
journal; existing journals over200 are preserved and immediately proceed to
fallback. Fallback uses the offline native random proposer with deterministic
seeds, strict parsing, no cross joins and uniqueness against the shared30 and
all additional starts. Existing completed tasks remain intact. The offline
recipe ultimately used cap40; this campaign deliberately uses the user's
new cap200. Source tags distinguish trained_warm_start_model from
random_valid_fallback, and historical attempts above the cap are explicit.

Peptide requires250 distinct valid MODEL-GENERATED sequences. Temperature,
top-p, top-k, prompts and constraints are unchanged. Four journals that reached
the old25000 attempt limit now get up to50000 total model samples. No random
peptide fallback is enabled. Exhausting the new cap leaves that task incomplete
and holds the all50-task gate. More workers do not guarantee model diversity.

Every generated batch commits raw answers, validation outcomes, seeds and
per-attempt replica/policy provenance to SQLite before progress is published.
Task outputs are atomically published only after all accepted rows revalidate.
Each replica is restarted independently up to3 times after failure; CUDA OOM
reduces that replica's batch size to1. Peers continue when a replica fails.
Workers stop gracefully at batch boundaries if the parallel STOP file exists.

Logs: logs/worker_N.log. Worker progress: workers/N.json.
Launches and restart receipts: launches/worker_N.json.
Errors: errors/. Supervisor snapshots: supervisor_0.json and supervisor_4.json.
The launch groups own disjoint replica locks. After a supervisor finishes, a
restart may safely rescan its original worker IDs; completed tasks are skipped.

This stage generates warm-start pools only. It does not execute PostgreSQL,
APEX scoring, BOLT optimization, or subsequent cumulative training. Those gates
remain closed pending complete validated and scored pools and audited full
optimization receipts. Existing separate RGPE services/workers were not changed
by this migration.

Checks passed before launch: checkpoint hashes, accepted-journal replay,
over-cap query fallback with strict distinct valid plans, deterministic fallback
resume, and task-lock exclusion. Four-instance GPU1 pilot generated durably at
approximately75GB total GPU allocation without CUDA memory errors.
