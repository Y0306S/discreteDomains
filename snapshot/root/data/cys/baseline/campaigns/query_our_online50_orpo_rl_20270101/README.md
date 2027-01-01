# Query online batch 1 ORPO and RL setup

Status: prepared scaffold; no training launched.

The local duplicate TaskSet pipeline and its automatic recovery job were stopped
when the user redirected this host to query. TaskSet journals and checkpoints
remain intact; no remote workload was changed.

The proposed adaptation cohort is the existing first50 query online task order.
The original stock Qwen3.5-9B base is the proposed ORPO parent, followed by RL.

The source has been identified: the stock Qwen3.5-9B + frozen trained FSBO
query campaign exported on Hugging Face. Its public snapshot contains100 complete
800-observation histories and covers30 of the fixed first50 query cohort. The
other20 are prioritized in the fresh missing100 recovery campaign at
`../query_stock_qwen_fsbo_missing100_authorvae_20270101`.

No ORPO dataset, immutable training protocol, or RL jobs have been frozen yet.
The source-availability flag in that recovery controller does not launch training.
Do not substitute BOLT/SemanticOPT histories or train on only30 tasks.
See `reports/stock_qwen_hf_source_audit.json` for the pinned HF revision and audit.

The older train800 preparation, resource scheduling, and queue launchers are
disabled here. Their source copies are retained under operations/legacy_reference
for adaptation after the cohort is selected. They must not mutate the original
experiments or train on800 queries for this first50 request.
