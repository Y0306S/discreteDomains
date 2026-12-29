# Concurrent query and peptide execution

User authorized peptide to start before the final query task finishes.

The original scheduler was stopped after verifying its PID and start ticks. No evaluation worker was signalled. The replacement scheduler owns the original queue.lock and validates query group 4 independently while advancing peptide cohorts. Original host queues retain the existing query process and admit no new stages while state.json is concurrent.

The separate peptide host queues use peptide_state.json and shared cohort claims. Each excludes CPU groups reserved by the original host queue. The last query slot becomes available to peptide after it exits. Per-task failure quarantine, PAUSE, STOP, memory admission, immutable oracle receipts, pinned worker code, original recipe/config hashes, saved warm starts, and author frozen VAE policy are preserved.

Peptide remains four cohorts of 50. All 50 must complete and pass history/training hash validation before cumulative shared training (100,000 steps, source replay). Training must complete and reload successfully before the next cohort starts. Training uses Host4 after the cohort workers drain. No query data enter peptide training.

Initial verified allocation: Controller 1 query x 15 cores + 1 peptide x 15; GPU server 2 peptide x 12; Host4 and Host5 each 8 peptide x 8. Total 19 peptide workers / 167 assigned cores, plus 15 query cores. Remaining six cores support services. CPU usage varies by fit, inference, and oracle phase; allocation does not assert continuous 100% utilization.

Evidence: before.json, handoff.json, HOST.verified.json, verified_started.json. Process labels: concurrent_scheduler, peptide_HOST_queue. Dispatch: dispatch/peptide_HOST.json. Training uses existing peptide_trainingN labels. Original scheduler must not be restarted concurrently.

## Increased concurrency

Peptide workers were gracefully stopped at durable batch boundaries; all 19 had no pending batches or unknown oracle calls. CPU groups were divided into up to four cores each. Verified allocation: Controller 4 peptide workers / 15 cores, GPU host 6 / 24, Host4 16 / 64, Host5 16 / 64: 42 peptide workers while the final query retains 15 cores; capacity increases to 46 after query completes. Admission reserves fixed host headroom plus 2 GiB projected additional growth per worker, with current use already charged. All prior immutable oracle receipts were hash-verified. Evidence: resize_checkpoint_audit.json, HOST.resized.json, resize_verified.json.

## Exclusive CPU promotion for final cohort task

The query completed and peptide cohort 1 had 49/50 complete. The last task had no pending batch or oracle-unknown marker, so the in-flight target-model fit was stopped and replayed from its last committed event. All prior immutable item/scored/features receipts were hash-verified. A dispatch race briefly let the controller queue claim the task; it was stopped and the task was then assigned to Host4 with all 64 quota cores. Other peptide queues were restarted after the claim existed. Host4 reports 64 CPU affinity and the aggregate cgroup sample was about 50 CPU cores used over five seconds. No SQL/APEX result was replayed or discarded; no failed receipt was created. Evidence: scale_pep_918_20261215/.

## pep_976 recovery (2026-12-18)

The sole remaining cohort 3 task stopped after 1,008 consecutive cached proposals at 3,722 fresh evaluations. On the user's continuation request, its checkpoint, failure receipt, and all 4,151 immutable event receipt hashes were preserved. With no pending batch or unknown oracle call and the task lock acquired, the TuRBO length was reset from 0.025 to the default 0.8 and duplicate-only and trust counters reset; observations, features, RNG, and model weights were retained. All queues were drained first to avoid a claim race. Host4 resumed the task with its full 64-core allocation; other queues were then restored. The host dispatcher now recomputes default CPU groups at each admission so the final-task promotion cannot persist into cohort 4. Evidence: recover_pep_976_20261218/.
