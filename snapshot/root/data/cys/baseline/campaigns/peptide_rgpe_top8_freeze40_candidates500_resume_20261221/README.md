# Peptide RGPE continuation: top8, freeze40, 500 candidates

Authorized 21 December 2026. This resumes the stopped December3 RGPE run in a
new directory and records a changed method identity. Original files are retained.
It is a continuation with a legacy prefix, not a fresh run of the modified method.

- Retain the eight source GPs with lowest ordered-pair ranking loss on each
  target's original100 initialization observations, with original source inventory
  order breaking ties. The selection is fixed. A ninth ensemble component is the
  target-task GP. All sources come from train800; none from the held-out test200.
- Bootstrap ranking uses100 resamples, with the existing weight dilution policy.
- Fit the objective GP, ensemble weights, and constraint GP through acquisition
  round40. The GP used to propose round40 sees data through round39. From round41,
  freeze their parameters, observation data, output scaling, and ensemble weights.
  Continue recording new evaluations and updating the incumbent/trust region.
- The legacy checkpoints did not save target GP snapshots. For checkpoints
  already past round40, reconstruct the target once from observations whose round
  is below40, then save it. Rebuild a frozen constraint from the same prefix once
  because the legacy constraint weights may have seen later observations. These
  reconstructions use no additional oracle evaluations. They do not reproduce
  the old80-source model's historical round40 parameters exactly.
- Save compact target snapshots durably with task state. Restoring a process
  rebuilds Cholesky caches with optimizer=None; it does not optimize or add data.
- Generate500 local latent candidates instead of1500; screen100 by target EI
  instead of200; retain constrained joint Thompson batches of50. This changes
  the search policy and can affect optimization quality.
- Keep the original frozen author peptide VAE. No representation training.

The existing RGPE budget is preserved, without resetting any task counters:
100 saved starting observations, then stop at4000 acquisition proposals OR4000
fresh oracle evaluations including recenter evaluations, whichever happens first.
Cached repeats do not count as fresh. This older RGPE protocol is distinct from
the250+3750 protocol of the later BOLT/continual-FSBO runs. It does not guarantee
4000 unique newly evaluated peptides.

Migration preserved77 partial checkpoints and their exact observation rows, with
no pending requests. Six completed legacy archives remain at their original paths
and retain their original method identity. Queue194 tasks:77 continuations plus117
untouched tasks. `evidence/migration.json` records hashes, identities and counters.
Aggregate reports must distinguish these six legacy completions and the legacy
prefixes of the77 continuations from evaluations using the modified method.

CPU queues run independently on Controller (three workers,30 allocated cores),
LLMOptimizer4 and LLMOptimizer5 (16 workers and64 allocated cores each).
Memory admission can reduce concurrency. Allocation158 cores is not a measurement
of continuous CPU usage. Four FP64 math services use GPUs0–3; eight author-VAE/APEX
services use GPUs4–11. Existing unrelated services are retained. Controller-owned
SSH forwards connect the CPU hosts. Worker failures are isolated and quarantined;
healthy tasks continue, and the next assigned task enters a free slot.

Oracle requests have a shared synchronous SQLite receipt ledger. A repeated
completed request returns its saved response, including across services. A request
left in_flight after a service failure is refused until its outcome is reviewed;
it is not silently replayed. One known peptide was scored for the preflight, outside
campaign accounting; repeated requests produced one actual call, and the result
matched within the existing audit's numerical tolerance. Legacy observations were
not rescored or replaced.

`evidence/preflight.json` indexes migration, boundary/source-selection tests, real
eight-source GP fitting, posterior sampling, identical fresh-process restoration,
round41 fit rejection, and durable cross-service oracle deduplication. Code, recipe,
original dependencies, source payloads and author checkpoint are hash-checked.

Inspect `dispatch/{host}.status.json`, `rgpe/runs/{task}/progress.json`, task logs,
and `telemetry/{task}/roundN.json`. `PAUSE` holds new admissions; `STOP` exits the
dispatchers and holds new admissions. Existing task workers drain to their budgets.
Detached queues survive chat completion, but not a server reboot. Start/resume
LLMOptimizer4/5 with `code/manage.py queue --host HOST`. Start the controller with
`code/controller_dispatch.py --host Controller`; its admission accounting credits
clean inactive file cache and half of reclaimable slab while preserving the8GiB
reserve and6GiB growth allowance. Dispatcher locks prevent duplicate queues. Use `code/manage.py gpu` on LLMOptimizer3 and `code/manage.py tunnel
--host HOST` on the controller to restore the recorded services/forwards.
