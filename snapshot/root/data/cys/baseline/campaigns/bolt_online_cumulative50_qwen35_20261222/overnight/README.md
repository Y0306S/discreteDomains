# Automatic BOLT query and TaskSet cycle

Authorized on 2026-12-24. The detached `controller.py --interval 60` checks both
domains every 60 seconds. Resumed on 2026-12-26 with four A800 GPUs.
It releases generation/training GPU processes before starting the CPU stage;
it does not reprovision the machine or change the cloud billing instance type.

Each domain independently completes all 50 tasks in its current cohort, then:

1. Export the same top ten distinct, finite measured configurations per task
   from every completed cohort. The original first-50 dataset is preserved.
   Query labels exclude censored/infeasible observations.
2. Start full five-epoch SFT from raw Qwen3.5-9B, with the established learning
   rate, optimizer, batch size, accumulation, schedule and seed. Query and
   TaskSet share A800s 0–3. The controller admits one GPU training or generation
   stage at a time, reserving the group using live PID/start-time records before
   model loading. The sixteen workers of one generation stage share that
   reservation. Only one resumable optimizer checkpoint is
   retained for each new training stage; final model weights are retained.
3. Generate recommendations for the next 50 held-out tasks using four model
   instances per assigned GPU. Query keeps 30 original shared measurements,
   adds 20 distinct generated plans, caps model attempts at 200 and fills any
   shortage using the existing native valid-random proposer. Future TaskSet
   cohorts collect ten distinct valid recommendations, also capped at 200 model
   attempts, then fill any shortage with distinct native ConfigSpace samples.
   TaskSet retains assignment repair, but rejects whole-default fallbacks with
   no usable model assignments. The running cohort's saved starts are unchanged.
   Both domains journal every raw output and label random fallback provenance.
4. Release GPU models and launch CPU evaluation. Query remains 800 total
   configurations = 50 initialization + 75 batches of ten, with the frozen
   author VAE and 50-second SQL timeout. TaskSet remains 100 evaluations = ten
   recommendations + 90 LOLBO trials, with its existing oracle protocol.
5. Repeat through the registered 200 tasks. Training prefixes are 100 then 150
   tasks; there is no extra training after task 200 without a subsequent cohort.

The three existing query hosts and existing PostgreSQL databases are reused
under their exclusive leases. New query cohorts use 31 lanes: seven local
lanes on CPUs 50–77 and twelve on each remote CPU server. Local TaskSet owns
CPUs 0–49; two local quota cores remain for support work. The current TaskSet workers and running query
tasks are preserved. Peptide remains paused. This controller does not start
new online FSBO/RGPE campaigns.

Every completed evaluation, training-data/model-verification stage and generation
stage is queued for digest-verified publication to
`shansoround/discrete-domains-results`. Uploads retry independently. Archives
contain measured histories, proposal/generation records and provenance; model
weight tensors remain on persistent shared storage and are not included in
these results uploads.

Status: `state.json`; ownership: `process.json` and `controller.lock`; job logs:
`logs/`; validated stages: `stages/`; backup receipts: `backups/`.
The independent `guard.py` adopts the existing controller and restarts it if
it exits unexpectedly. Guard ownership and health are in `guard_process.json`
and `guard_status.json`.
The stable loop ID is `bolt-query-taskset-overnight-20261224` and its monitoring
record is `/root/.codex/loops/bolt-query-taskset-overnight-20261224/state.json`.
The detached process runs without an open chat, while this server remains on.
It does not send future chat messages by itself.

On 2026-12-25 the user requested a temporary hold for reducing this server to
four GPUs. `RESIZE_REQUEST.json` now admits only the current TaskSet cohort-3
generation and result uploads; it blocks new training and CPU evaluation.
The controller checks every 60 seconds, waits for all 50 generated task files,
all owned stage processes to exit, verified Hugging Face backup receipts, and
all local GPUs to release their memory. It then writes `PAUSE` and
`READY_FOR_4GPUS.json` and exits; the guard also exits on `PAUSE`.
`resize_status.json` records the current drain barrier. Existing model weights,
raw-response journals and evaluation histories are retained. Before resuming
on four GPUs, remap both domains to GPUs 0–3 and serialize their GPU stages;
the original query mapping to GPUs 4–7 must not be reused. This temporary hold
overrides automatic overnight continuation until explicitly resumed.

The resize hold was cleared on 2026-12-26 after verifying four visible A800s,
both completed generation manifests and their Hugging Face receipts. The
original hold markers and activation evidence are archived in
`operations/resume_four_gpus_20261226/`. The guard and 60-second controller
are active again. TaskSet cohort 3 (tasks 101–150) runs CPU evaluation from
the saved ten starts/task. Query remains explicitly held in `DOMAIN_HOLDS.json`
at 25/50 completed tasks because the prior SQL temporary-file I/O errors need
outcome reconciliation before retries. This domain hold does not stop TaskSet.
The four-GPU instance currently has a quota of 40 CPU cores and 400 GiB RAM.

Query resumed later on 2026-12-26 after reviewing all 25 failed journals:
each recorded a terminal temporary-file read I/O error and none had an
ambiguous started measurement. The journals were snapshotted before releasing
the reviewed failure flags, and hashes of all 893 previously completed new
measurements were retained for comparison. Existing completed task results
were preserved. The two remote hosts now use seven query lanes each, with
PostgreSQL spill files on host-local tmpfs instead of the failing shared
filesystem. The existing 2-GiB per-process temporary-file limit and 50-second
SQL timeout are retained. All fourteen lanes passed database row-count checks
and real forced-spill sorts. The local query lanes remain disabled after the
instance restart; TaskSet evaluations continue independently. Current and
future cohorts use the audited `query_allocation_override.json` topology.
Recovery evidence is under
`../cohort3/query/evaluation/operations/storage_recovery_20261226/`.
`DOMAIN_HOLDS.json` no longer holds Query. The automatic all-50 completion
barrier still gates cumulative training and generation for tasks 151–200.

Create `overnight/PAUSE` to stop admitting new stages. Existing evaluations and
training jobs continue; generator workers finish their current inference and
save their journals. Remove the marker and relaunch the controller to resume.
Job PID/start-time records and stage completion receipts prevent duplication.
Unexpected SQL outcomes and invalid scientific results are held for review;
other tasks/domains continue.

Completion triggers are durable verified stage records, checked every 60
seconds, rather than transient Unix signals: all 50 evaluations → cumulative
training → verified final model → completed generation → CPU evaluation.

Validation includes all-50 and held-out-task barriers, censored/nonfinite label
filtering, upload-failure isolation, real GPU inference for both models, all 50
query warm-pool validation checks, cloned-runtime dependency pins, and a fresh
TaskSet supervisor launch with 50 initially missing task databases.
