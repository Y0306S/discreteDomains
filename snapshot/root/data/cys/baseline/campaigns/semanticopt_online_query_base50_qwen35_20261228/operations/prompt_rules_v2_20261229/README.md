# Explicit query join-plan rules, 29 December 2026

User-requested amendment: `query_aliases_explicit_v2_20261229`. The original
prompt supplied SQL, tables, operator IDs and a five-integer join format, but
left alias ranges, component semantics and canonical representatives implicit.

`query_prompt_rules.py` derives allowed pairs, N, N-1 joins and 5*(N-1) integers
from the same query table counts used by the production validator. It explains
zero-based table IDs, one-based alias IDs, flattening, distinct-component joins,
the inherited left representative, final tree completion, semantic preservation,
novelty and numbered JSON output. It does not repair model outputs.

`batch.py` is the amended batch builder. New user messages carry the rule version
and hash. Each accepted proposal records the policy extracted from its actual
durable request, so replaying a legacy request does not relabel it as v2. Random
fill records the policies of the attempts that preceded it. Previously saved
batches and requests remain untouched. Retry prompt reuse stays enabled.

Deployment uses the existing campaign `STOP` marker for cooperative yield after
the current evaluation, without signalling SQL. `install.py` requires all task
claims and evaluator locks, archives task boundaries, installs the two code files
and updates pinned hashes with a linked amendment. It leaves `STOP` in place for
verification before restarting the original and extra host supervisors. Recipe,
models, initialization, budgets, validator and SQL settings remain unchanged.
Two long inference waits were checkpointed with `quiesce_inference.py`: it held
a SQLite write barrier, required no pending SQL, verified the exact broker body
against the saved messages/settings/RNG, and checked the worker PID/start time
before stopping that worker. The broker requests continued. Resumed workers
recover those same request IDs; no inference response or SQL result is invented.
`inference_quiescence.json` records these two cases.
`original/` preserves the old identity and batch code; `policy.json` records the
exact amendment and per-task boundary; `installed.json` and `resumed.json` record
deployment. These segments form a mixed-policy continuation, not a clean ablation.

On a restored original layout, check without inference or SQL:

```bash
cd /root/data/cys/baseline/campaigns/semanticopt_online_query_base50_qwen35_20261228/operations/prompt_rules_v2_20261229
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.. /root/data/cys/envs/bolt_clean_venv/bin/python -m unittest test_query_prompt_rules test_recovery -v
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 /root/data/cys/envs/bolt_clean_venv/bin/python check_prompt_envelope.py
```

The envelope check validates the exact 50 initial plans for each of 50 queries
and tokenizes initial and ongoing prompts, including a synthetic retry-feedback
case. Recent measurements can be shortened by the existing window policy; the
fixed 50 initial observations and new join rules stay present.
