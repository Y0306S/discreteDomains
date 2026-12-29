# TaskSet BOLT / SemanticOPT live-run audit

Snapshot: 2026-10-31 15:43:36 China time (07:43:36 UTC). This audits the independent test campaign, not completion of earlier model training jobs.

## Finding: result persistence failure, fixed for new evaluations

Three BOLT trajectories and eight SemanticOPT trajectories paused after an evaluator finished but the strict JSON result writer rejected NaN/Infinity auxiliary diagnostics. Their original measured outcomes were not committed; scratch was already removed. These 11 trajectories remain paused and incomplete. Their database backups, pending configurations and error evidence are preserved here. No unknown evaluation was repeated, assigned an invented score or marked complete.

The writer now preserves finite measured objectives, stores nonfinite auxiliary diagnostics as null with explicit original-value/path annotations, and turns a reported success without a finite objective into an unscored failure. Strict JSON remains enabled. Seven regression tests passed. A separate real 1,000-step diagnostic reproduced NaN test-loss / infinite replica test-loss and committed its finite objective correctly (writer_diagnostic.json). This was an independent stochastic diagnostic draw and does not replace the missing production result. No naturally occurring annotated production result was present at the final snapshot, so production exposure to the specific repaired case is not yet observed.

The patch is registered in maintenance_revisions.json with old/new source hashes and a backup. Original protocol and campaign ledger identity are unchanged. Existing evaluator processes imported the previous writer at startup and can still encounter the old error; subsequent evaluations import the fix. Other campaign jobs were not changed.

## Progress

| Method | Tasks started | Committed evaluations | Paused trajectories | Fully completed tasks |
|---|---:|---:|---:|---:|
| bolt | 59/200 | 1,733/20,000 | 3 | 0 |
| semanticopt | 56/200 | 188/20,000 | 8 | 0 |

BOLT starts generated: 591/2,000; ten starts fully committed for 59/200 tasks. All committed evaluations currently have a finite success result under the frozen oracle definition. This does not mean every optimizer candidate trained stably or improved: auxiliary final losses can diverge while the defined minimum validation objective remains finite. BOLT and SemanticOPT each still require 100 attempts per task; neither run is complete.

## Integrity checks passed

- Transaction-consistent SQLite reads found no attempt-count, scoring, task identity or phase violations. Initial non-transactional snapshot mismatches were measurement artifacts; ledger_audit_consistent.json supersedes ledger_audit.json.
- Recomputed committed objective/performance values agree with the frozen validation-normalization formula. No fabricated or nonfinite committed objective was found.
- Frozen 200-task held-out split and separation from train838 verified. Generated starts and production configurations validate against the conditional optimizer configuration space.
- Config audit inspected 555 generated starts, 1,632 BOLT configurations, 182 SemanticOPT configurations and 55 BOLT checkpoint digests at its earlier snapshot. No violations. First ten BOLT configurations match their newly generated starts; SemanticOPT initial proposals match their saved proposals.
- BOLT follows ten learned starts followed by LOLBO, with 100 total attempts; SemanticOPT uses five starts then candidate-selection decisions. Evaluations use 1,000 steps, one replica, eval_every=1,000 and the agreed minimum validation objective. No timeout overrun was found in the sampled active evaluations.
- The 20 prelaunch contract/ML parity tests remain the algorithm-validation evidence; the infrastructure-only patch passed seven additional tests. Full ML behavior is validated on the recorded fixtures, rather than inferred from similar-looking code.

## Performance and live services

All 32 local and 33 host4 coordinators are alive. Broker and SemanticOPT replica report ready, no current inference error, and all 256 adapter tensors exactly verified. GPU0 is generating BOLT starts; GPU3 is serving SemanticOPT. No GPU out-of-memory failure was found.

SemanticOPT inference is the main observed bottleneck: the earlier 55-request production sample averaged 38.5 seconds generation plus 1,002 seconds (16.7 minutes) in queue; maximum observed queue wait was 2,017 seconds. At the final health check there were 27 queued requests. No token-limit hits or request-setting violations were found in that sample. Spare CPU capacity therefore cannot remove this GPU queue.

The GPU handoff is still waiting, correctly, for all 2,000 BOLT starts. GPU0 has not yet become the second SemanticOPT replica. The planned handoff should increase inference capacity after that milestone. The live long-history validation covered 29,572 input tokens; the configured 65,536 ceiling was not fully live-probed.

## Outstanding issues

1. The 11 paused trajectories have unknown original outcomes and prevent a complete 200-task comparison. A defensible recovery/exclusion decision must be recorded before final aggregation; do not silently replay them.
2. SemanticOPT is slow because of inference queueing. Existing GPU handoff has not occurred yet.
3. The writer fix is verified by regression tests and an independent live reproduction; it cannot recover already lost production results.

Paused trajectories:

- bolt: `losg_tasks_family_seed23`, `losg_tasks_family_seed96`, `losg_tasks_family_seed5`
- semanticopt: `maf_family_seed22`, `char_rnn_language_model_family_seed71`, `maf_family_seed88`, `char_rnn_language_model_family_seed20`, `rnn_text_classification_family_seed63`, `rnn_text_classification_family_seed57`, `maf_family_seed99`, `nvp_family_seed68`

## Evidence

- progress_before.json and progress_after.json: timestamped progress/error snapshots.
- ledger_audit_consistent.json: consistent result/phase/scoring audit.
- config_audit.json: split, configuration and checkpoint checks.
- inference_audit.json: production queue, generation and request settings.
- result_integrity_tests.log: seven regression test results.
- writer_diagnostic.json: real nonfinite-diagnostic persistence reproduction.
- services_after.json and remote_workers_after.json: final service / worker checks.
- resource_local.json and resource_remote.json: CPU/RAM samples.
- *.sqlite and *.state.json: backups of all 11 paused trajectories.
