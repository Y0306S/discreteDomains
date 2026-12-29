# Query RGPE: original Bao starts, fixed top80, bootstrap100

This campaign runs 200 held-out CEB queries. It preserves all 49 original Bao rows per query, including their order, plan IDs, runtimes and censoring. Canonical plan encoding uses the frozen original author VAE. The observations are imported, not re-executed.

Budget per query: 800 observations = 49 Bao starts + 751 fresh SQL measurements (75 batches of ten and a final batch of one). Timeouts count toward this budget. The target GP and source ranking use the first uncensored observation per canonical plan; timeout lower bounds are never fitted as exact runtimes.

Of the 800 historical training tasks, 788 have a usable source GP. Select 80 once by mean-only ordered-pair ranking error, breaking ties by source inventory order. Those source identities stay fixed; bootstrap100 ensemble weights for the 80 sources and target GP update every acquisition round. All 49 Bao rows represent only 1–6 distinct uncensored plans per query: 142 queries can be screened immediately, while 58 need feasible Sobol exploration until they have at least two distinct uncensored observations. Exploration is counted within the 751 fresh measurements; these tasks defer their one-time source screening until then. Source screening never uses other methods' optimized test-query proposals.

Acquisition: 1,500 Sobol latent candidates in the native LOLBO trust region, target EI shortlist of 200, then full correlated RGPE Thompson sampling without replacement. Frozen VAE decoding rejects fallback substitutions, duplicates and cross joins. No random fallback after normal RGPE acquisition failure. A task pauses after exhausting its decoding retries. Native trust-region adaptation/recentering remains in use.

## Execution and status

Run on cs-94bac-0693e-server:

```
/root/data/cys/envs/bolt_clean_venv/bin/python -u launch.py supervise
```

The controller imports/encodes Bao, screens sources, verifies one real ten-proposal canary, then starts eight local one-core optimizers. SQL runs in eight exclusively leased PostgreSQL instances on LLMOptimizer4. Eight existing GPU VAE services on LLMOptimizer3 are reached over SSH forwards. The previous queued RGPE SQL campaign is paused; its VAE supervisor is retained.

- `status.json`: campaign stage, completed tasks, fresh measurements and worker states.
- `services/worker*.status.json`: task and process identity per slot.
- `runs/<query>/progress.json`: durable measurement progress.
- `runs/<query>/runtime.sqlite`: proposal and SQL journal; completed calls are reused on resume.
- `runs/<query>/complete.json`: final 800-observation history.
- `task_pauses/<query>.json`: task-local failures; audit before retrying.
- `evidence/canary.json`: real SQL canary outcome.
- `prefilter/<query>/selection.json`: selected source identities and ranking evidence; explicitly deferred for cold starts.

Create `PAUSE` to drain at batch boundaries. Never automatically replay an ambiguous SQL journal entry. Database leases are held on the database host, not merely on the optimizer machine. A failed slot is not automatically restarted.

## Validation

`test_budget.py` verifies that resuming after one batch retains Bao49, performs exactly 751 new measurements, and ends at 800 observations with a final partial batch. The acquisition adapter was checked against the installed BoTorch API for batch sizes one and ten. The first canary attempt exposed a pre-SQL adapter incompatibility; its zero-measurement journal is archived in `evidence/canary_pre_sql_bridge_incompatibility`.

`evidence/cpu_benchmark.json` uses a training-only task: bootstrap weights took 10.91 s with 787 sources and 3.50 s with 80. This is not an end-to-end speedup or an optimization-quality result. Runtime estimates require production stage timings.

## Current deployment: full CPU allocation

The original eight-worker launcher was superseded by persistent host-local supervisors on LLMOptimizer4 and LLMOptimizer5. Current deployment is 48 workers/48 databases, 24 VAE services, and all192 logical CPU slots assigned across the two CPU servers (128 cores of CPU-time quota). See `operations/full_cpu_20261130/README.md`, its `allocation.json` and `validation/full_allocation.json`. Scientific recipe and budget remain unchanged. The root `status.json` now reports the distributed deployment. Restart operations through the host-local operational supervisors; do not restart the obsolete `launch.py` controller alongside them.
