# Query RGPE top80 / bootstrap100, queued after BOLT

This separate campaign adapts the peptide pilot in
`peptide_rgpe_top80_bootstrap100_test4_20261123` to the same 200 held-out queries
as the current BOLT/LOLBO run. It does not extend or modify the peptide pilot.

Each query starts with the **exact saved 30 BOLT initialization plans**, runtimes,
ordering, censoring and provenance. They are reused observations, not newly drawn
random plans. They are included from evaluation 1 in convergence plots. There
are 77 additional batches of 10, giving 800 total evaluations per query (80
ten-evaluation plotting blocks). The inherited 50-second SQL cap and censored
failure handling remain in force.

The existing query model bank contains 788 completed, reload-verified GPs from
the train800 split; twelve source queries were excluded for having fewer than
two distinct uncensored plans. No held-out query is a source. Those models use
the frozen **original author query VAE**, not the subsequently trained VAE used
by the current BOLT campaign. The queued VAE handoff therefore loads the matching
author checkpoint and re-encodes the same starting plans; source GPs are reused.

One shared preparation stage ranks all 788 source mean predictors on each
query's uncensored initialization observations, then fixes its best 80 sources
for the entire run. RGPE weights are recomputed each round using the upstream
100-resample bootstrap algorithm and probabilistic-ld dilution with horizon 800.
The target GP models uncensored runtime seconds; candidate acquisition uses the
peptide pilot's 1500 Sobol candidates → target expected-improvement shortlist
of 200 → correlated RGPE Thompson batch, adapted from 50 to 10 query plans.
Candidates use the native unbounded LOLBO trust region and incumbent policy.
All measured plans are represented by their actual canonical VAE posterior means.
Decoder substitutions, duplicates and cross joins are rejected. A batch still
underfilled after 200 latent attempts pauses only that task; no global random
fallback is silently introduced.

`run_queue.py` runs detached, independently on Optimizers3/4/5. The queue gate requires
**all 200 BOLT tasks to have valid 800-observation completion records**, including
the currently deferred tasks. Waiting for just the runnable subset or a stopped
worker is insufficient. No RGPE model serving, acquisition, SQL, or resource
takeover begins before that gate. A bounded training-only validation is allowed
while preparing the queue and makes no SQL calls.

After the gate opens, Optimizer3 stops only the owned BOLT VAE supervisor and its
16 owned services, then starts 16 independently supervised author VAE services
on the same ports. Existing direct forwarded ports and the existing token path
are retained. The CPU agents verify database identities and idleness and obtain
the existing per-slot BOLT database leases before launching 15 workers on each
CPU host. CPU and PostgreSQL affinities and query limits remain unchanged. No
LLM services are launched and Optimizer2 is not required after queue deployment.

Each SQL task uses the existing BOLT durable proposal/measurement journal state
machine with a distinct RGPE identity and folder. Completed measurements are
never replayed. An ambiguous interrupted measurement or crashed SQL worker is
reported for audit, while independent workers continue. Task failures are local
to `task_pauses/`. Artifacts and checksums are pinned in `recipe.json`.

Queue state: `queue/job.json`, `queue/ARMED.json` and per-host `queue/*.status.json`.
Preparation evidence: `initialization/`, `prefilter/`, `evidence/`. Results:
`runs/<query>/{runtime.sqlite,progress.json,complete.json}`. The peptide campaign,
current BOLT recipe, measurements and task pauses remain separate.

To prevent a queued handoff, create `CANCEL` here. To pause an already-running
RGPE campaign, create `PAUSE` and allow all SQL workers to finish their current
saved batch; inspect active sessions before reallocating databases. Canceling a
queue agent is not a substitute for draining active SQL.
