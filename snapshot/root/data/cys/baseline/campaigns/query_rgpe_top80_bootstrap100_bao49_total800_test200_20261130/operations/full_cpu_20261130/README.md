# Full CPU allocation for original-Bao query RGPE

The scientific recipe, original 49 Bao observations, fixed source selection and total 800-observation budget remain pinned in the parent campaign. This operational rollout uses two persistent host-local supervisors on LLMOptimizer4 and LLMOptimizer5, with 24 optimizers and PostgreSQL instances per server.

Each server exposes 96 logical CPUs but is limited to 64 CPU-seconds per second by its cgroup. Each optimizer is pinned to one logical CPU and its PostgreSQL instance to the next three; all 96 logical CPUs have an assigned process. Thus 192 logical CPUs are assigned across the fleet, with 128 cores' worth of aggregate CPU time. This assignment does not imply 100% utilization: workloads alternate between GP acquisition, GPU decoding and SQL execution.

The runtime uses all 24 healthy frozen author-VAE services on LLMOptimizer3 via existing forwards. The operational VAE manifest replaces the obsolete local forwards without changing the scientific recipe or decoding seeds. Four databases were added: two RAM copies on LLMOptimizer5 and two disk copies on LLMOptimizer4. Exact placement, paths and affinities are in `allocation.json`.

The first RAM-copy attempt on LLMOptimizer4 exhausted its 128-GiB `/dev/shm` filesystem, despite available cgroup RAM. Only incomplete, never-started copies were removed. The mount could not be expanded. Full SQL concurrency also exposed the same filesystem constraint for parallel-query DSM on LLMOptimizer5. The rollout therefore drains batches, leases every database, and restarts PostgreSQL with `dynamic_shared_memory_type=sysv`. This retains RAM-backed parallel shared memory outside the `/dev/shm` tmpfs filesystem. Database identities and cardinalities are checked after restart. Per-instance before/after evidence is in each host's `memory_configuration` directory.

GP IPC recovery retries a dead posterior process at most three times. It restores the last acknowledged fit with identical observations and seed before repeating the exact RPC. Semantic/model errors propagate. Validation deliberately killed a GP process and confirmed bitwise identical posterior samples after restoration. Production recovery events record the child exit code in `ipc_recovery.jsonl`.

Known failed, read-only SQL statements with logged PostgreSQL DSM `DiskFull` exceptions are explicitly audited as safe failures before resumption. Completed SQL results and persisted proposals remain unchanged. Unknown interrupted measurements remain blocked by the original journal policy. Audit evidence is in `recovery` and `validation/recovery_audit.json`.

Status: parent `status.json` aggregates the two host supervisors. Host `status.json` and `services/worker*.json` record worker and task identities; validate PIDs/start ticks on the named host. Parent task `progress.json` counts completed fresh SQL observations. `allocation.json` hashes operational code; the parent recipe continues to hash scientific implementation and inputs.

PostgreSQL RAM/disk placement, DSM configuration and the number of concurrent tasks affect measured wall runtimes and are recorded for interpretation of comparisons with earlier campaigns. Allocation does not change query plans, initial observations, GP algorithms, proposal budgets or score direction.

## Random valid-plan fallback amendment (2026-12-01)

The user authorized filling short RGPE batches with random valid query plans. The versioned extension is `rgpe_task_random_fallback.py`, derived from the pinned original `task.py`, and `rgpe_random_fallback.py`. `random_fallback_20261201/policy.json` records the base recipe, source hashes, trigger, constraints, and exact budget. This amends the original recipe's `random_fallback: false`; the original recipe and existing journal identities are retained for compatibility. The allocation explicitly records this amendment and its hash.

After the existing 200 latent decoding attempts, retain all accepted RGPE plans and fill the remaining batch slots with deterministic seeded random connected native join trees and native join operators. Reject canonical duplicates, observed duplicates (including censored observations), malformed plans, and cross joins. Encode random additions with the same frozen author VAE. Each fallback SQL observation counts toward the original 751 fresh measurements / 800 total observations, including the final batch of one. Random search is bounded at 10,000 draws and fails explicitly on exhaustion.

The durable fallback checkpoint preserves accepted acquisition proposals, random generator state, and added plans across encoder errors and restarts. The completed proposal and per-round fit metadata record the amendment hash and fallback count; each fallback observation is marked `random_valid_fallback`. Per-task `random_valid_fallback_provenance.json` lists the random plans and rounds. Existing completed SQL measurements and committed proposals are not rewritten.

Deployment drains at batch boundaries. The two previously failed proposal batches are reconstructed and staged without SQL before clearing their task pauses. Six tests passed, including generation of ten unique valid plans for every one of the 200 queries, partial-batch retention, final-one budget, bounded failure, and restart after invalid encoder output. Evidence is in `random_fallback_20261201/`.
