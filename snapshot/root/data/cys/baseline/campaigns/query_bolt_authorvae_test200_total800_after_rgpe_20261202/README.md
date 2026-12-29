# Full200-query author-checkpoint BOLT campaign, queued after RGPE

On2December2026the user requested stopping the20-query author-VAE experiment and queuing a full200-query BOLT run strictly behind RGPE. This is a separate fresh campaign. It reuses none of the previous20-query experiment's partial or complete continuation histories; those files remain preserved in their original directory.

## Scientific protocol

- Same200held-outqueries and saved30measured BOLT warm observations as the historical VAE80 BOLT run.
- Author checkpoint: /root/data/cys/logs/query_train800_author_fixed_20261004/native/vae/CEB_64_author.ckpt
- SHA256:83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1
-800total observations per query =30warm +77batches of10new evaluations. This is not800acquisition rounds.
-154000fresh evaluations across200queries;160000observations including shared warm starts.
- Frozen64DVAE, LOLBO DKL GP, BoTorch Thompson sampling, adaptive TuRBO;20initial GP training epochs and2update epochs;2000candidates,50-second SQL cap.
- Same latent-first bounded fallback: retain accepted VAE candidates; after200latent batches, fill only the shortfall with random valid, connected, unique native query plans. All fallback measurements count toward the800total budget and retain provenance.

Code copies and all input/model/policy hashes are pinned in recipe.json and operational_pins.json. The fallback policy is enabled consistently for all200tasks. The policy filename retains20261129to match the frozen installer's lookup; its content and hash belong to this separate campaign.

## Dependency and automatic launch

Two finite campaign_queue.py supervisors run host-locally on LLMOptimizer4andLLMOptimizer5. Each checks the RGPE dependency every60seconds. No experiment SQL or inference call occurs while the dependency is incomplete.

The gate requires all200completion files in query_rgpe_top80_bootstrap100_bao49_total800_test200_20261130, the pinned RGPE recipe/task set, zero task pauses, and valid complete records with751fresh+49warm=800observations and76rounds each. All completion hashes are recorded when the gate opens. A changed recipe, missing task, invalid budget or remaining pause cannot open the gate. Five dependency-gate tests pass, including199/200blocking, wrong budget and changed recipe.

Only after the gate opens do the supervisors verify all48author-VAE endpoint hashes and admit workers. The expanded fleet has capacity for40workers per CPU host /80total. It reuses48existing CPU-host PostgreSQL instances and4idle databases from the deliberately stopped20-query trial, plus28new verified offline-source copies. Admission first targets32workers per CPU host /64total, then adds at most one worker per host every120seconds while CPU use stays below54of64cores, CPU and I/O pressure stay below20%, and memory headroom remains at least24GiB (including only clean inactive disk cache that the kernel can reclaim; excluding RAM databases, shared buffers and dirty pages). Initial admission requires20GiB of the same conservative available memory. Existing RGPE/BOLT database-slot locks prevent overlap with draining jobs. Initial admission proceeds two workers per15-second cycle. New slots wait for their database readiness receipts. Database affinities are applied only under their lease after the RGPE gate opens; all96logical CPUs are covered, with worker groups sharing the64-core CPU-time quota. The optimizer shares a CPU with its local SQL group; PostgreSQL retains its original parallelism settings. Every database is validated under its lease: data directory, no other client sessions, pg_hint_plan, SystemV DSM, same memory settings and full title/movie_info row counts. GPU3 SQL instances are excluded because of earlier short-read and connection failures. GPU3 still supplies author-VAE inference through the existing24300–24323forwards plus new24324–24347forwards. This campaign uses those forwards directly; it does not depend on the previous experiment's temporary23300relays.

Status and host process identities:

- status.json aggregates actual task liveness reported by the two hosts.
- hosts/HOST/process.json identifies the finite queue supervisor. Validate PID and start_ticks on the recorded host before process actions.
- hosts/HOST/status.json shows queued/running/finished state, admission, actual task PIDs and memory headroom.
- hosts/HOST/dependency_verified.json is written only after validating all200RGPEresults.
- hosts/HOST/workerSLOT.json and supervisor_workerSLOT.json identify task and worker processes.
- Task journals are runs/TASK/runtime.sqlite; completed results are runs/TASK/complete.json.

Task/database locks prevent duplicate claims or shared SQL evaluation. Unknown interrupted SQL remains blocked for audit. Two task failures pause the campaign; no fake score or automatic corruption repair is permitted. Zero newly completed tasks plus queued state means the campaign is waiting, not stuck. If RGPE stops before200valid completions, this campaign intentionally remains queued.

Final read-only comparison against all200saved VAE80 histories is generated by compare.py after completion, with runtime in seconds and average rank under reports/. Historical execution date, database placement/contention and fallback history still limit causal interpretation.

To stop this new queue before launch, create STOP in this campaign directory. To drain running tasks safely, create PAUSE and retain all journals. Never use the stopped20-query campaign's launch.py for this full campaign.


## Expansion on2December

Operational scripts and deployment evidence are under operations/scale80_20261202. allocation.json defines the80-worker ceiling,64-worker initial target and48author-VAE services. services.py supervises only the24new GPU services and additional forwards; existing24services and RGPE remain untouched. provision.py prepares28new independent databases and validates4idle existing databases. copy_database.py refuses nonempty targets and verifies every copied file against the clean shut-down source. New copies use shared disk because tmpfs and container disks do not have enough space. Read-only SQL count checks do not count as optimization evaluations.

The queue still waits for all200RGPEcompletions. Its scientific protocol, checkpoint, warm starts, candidate settings and800-total budget are unchanged. Concurrency and CPU affinity affect timing/contention; compare resulting SQL measurements with that limitation. The previous operational files and recipe are preserved under operations/scale80_20261202/before. Updated recipe and operational hashes pin the expanded configuration before any new BOLT task starts. Eleven dependency/admission tests passed.


## Hardware handoff and requested warm50 amendment (pending)

The user subsequently requested20additional trained-warm-start-model recommendations for every one of the200queries, keeping800total observations: existing30+20additional warm observations, then75BOLT batches of10. This amendment has not yet been implemented in task.py/code/run_lolbo.py/recipe.json. Both queue supervisors were stopped while still queued with zero BOLT SQL; HOLD_FOR_WARM50 blocks accidental launch. Do not remove the hold or launch the current30-warm runner. All80database lanes and48author-VAE services remain available; RGPE runs independently on CPU4/5.

Next the user will switch the controller server to A800 GPUs. Load the exact trained query warm-start checkpoint query_warmstart_full800_20261112/model/checkpoint-1224; generate20additional valid unique plans per query, excluding the existing30, with durable request/response records and model hashes. Save and verify all4000accepted proposals on shared storage before telling the user the controller can switch again to64CPU cores. Evaluation of those20plans must happen after the RGPE dependency finishes and before that query's BOLT acquisition. Update and test50-warm/750-new/75-round budget accounting, per-query measured pools, reporting and hashes before releasing the hold. Current code remains intentionally held and still encodes the old30-warm/770-new protocol. The18-shard checkpoint is18,819,627,488bytes in safetensors; avoid attempting to load it onto a single15GiB A16 without an explicit placement plan. No warm LLM has been launched during this handoff.
