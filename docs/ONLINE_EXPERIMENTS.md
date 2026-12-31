# December online experiments and completed baselines

Updated 29 December 2026. The historical November recipes remain preserved;
the following are separate experiment identities. Source copies live under
`snapshot/root/data/cys/baseline/campaigns/` with the names below. Restore the
original layout before using the entry points. Full histories and model tensors
are separate artifacts, not supplied by a Git clone.

## Protocol map

| Campaign directory | Domain and protocol | Initialization and budget |
| --- | --- | --- |
| `fsbo_continual50_random50_query_peptide_20261208` | Query and peptide: seed123 orders 200 tasks into four disjoint cohorts50. Continue the shared FSBO prior for100,000 episodic Adam steps after cohorts1–3, using source replay plus all completed cohorts. Original author VAEs remain frozen; no VAE recentering. | Query: fixed random50 +750 proposal slots, batch10. Peptide: saved250 +3750 distinct fresh evaluations, batch50. |
| `bolt_online_cumulative50_qwen35_20261222` | Cumulative LLM warm-start learning followed by BOLT/LOLBO. Each later training prefix starts from raw Qwen3.5-9B for five epochs. Query/TaskSet controllers cover all200; peptide has a separate paused branch. | Query: shared30 +20 generated or labelled random-fill starts +750 BOLT evaluations,75 batches10. TaskSet:10 recommendations +90 LOLBO evaluations. |
| `semanticopt_online_query_base50_qwen35_20261228` | First50 queries with untouched Qwen3.5-9B, no adapter. Direct discrete batch proposals; no GP, EI, VAE or LOLBO acquisition. | Exact shared random50 measured starts +750 fresh SQL evaluations,75 batches10. At most four LLM requests per batch, then labelled valid-random fill. |
| `peptide_rgpe_top8_freeze40_candidates500_resume_20261221` | Fixed top8 source GPs selected from800 on100 initial observations, target GP, bootstrap100. The22December amendment fits target/constraint models every five acquisition rounds, final fit boundary40; later rounds freeze those models/weights.500 candidates,100 EI shortlist, constrained TS batch50, frozen author VAE. | Legacy100 saved starts. Stop at4000 acquisition proposals OR4000 fresh oracle calls, including recenter calls. This differs from250+3750. |
| `query_bolt_authorvae_test200_total800_after_rgpe_20261202` | Completed author-checkpoint query BOLT baseline; keep separate from the earlier VAE80 run. |50 starts +750 BOLT evaluations =800. Historical VAE80 comparison used30+770. |
| `peptide_bolt_warm250_test200_total4000_20261207` | Completed200-task native BOLT baseline. Author VAE initializes each task and can adapt within task after10 nonimproving acquisition rounds; this is not frozen-VAE continual FSBO. | Exact250 saved HF starts +3750 distinct new APEX evaluations, including recenter calls;4000 unique configurations/task. |
| `query_rgpe_top80_bootstrap100_bao49_total800_test200_20261130` | Query RGPE with Bao initialization and a fixed screened source subset; keep its own pinned recipe and source bank. | The directory name records49 Bao starts; 49 Bao observations +75 batches10 +a final batch1 =800 total; do not substitute the later random50 pool. |

The machine-readable capture/dependency report is
[`online-sources.json`](../migration/inventory/online-sources.json).
[`online-artifacts.json`](../migration/inventory/online-artifacts.json) records
saved model identities and verified publication receipts. They describe a dated
capture, not the current health of remote processes.

## What “online” updates

The requested **combined query method** updates the VAE, shared FSBO prior and
ORPO+RL proposal LLM between completed cohorts. Its dependency order, compatible
checkpoint promotion, validation/rollback and current implementation gaps are
documented in [QUERY_ONLINE_ADAPTATION.md](QUERY_ONLINE_ADAPTATION.md), added on
1 January 2027. The captured campaigns below implement separate component
protocols; none establishes a completed coordinated three-component run.

Continual FSBO updates its **shared FSBO prior between task cohorts** and resets
target fitting to that prior at each acquisition batch. Its validation split
remains the original source-validation split. It does not train the VAE.
The older peptide target-loss gate instead concerns **within-task VAE updates**,
with rollback. Preserve both identities in comparisons.

Cumulative warm-start training updates the **LLM between cohorts**: original
first50 examples plus the top10 distinct finite measured configurations per
completed task. Query training excludes censored/infeasible labels. Each prefix
trains from the raw base, not by continuing the previous SFT weights. Keep cohort
order, training data/selection, tokenizer/chat template, seeds, dataset hashes,
and the checkpoint that actually generated each cohort. Training after a cohort
must not be used to relabel its earlier predictions. The automatic controller
has100-task and150-task prefixes; the first50 handoff is recorded separately.

The new base SemanticOPT experiment has not yet trained an online model: it
evaluates the base model on its first50 tasks. Its completion handler writes a
training-ready **review** marker; it does not automatically promote/train the
next cohort.

## SemanticOPT validity and fallback diagnosis

The [29December completed-subset audit](../plots/audits/semanticopt_base50_20261229.json)
reads durable SQLite journals for10 completed tasks:

| Observation | Count |
| --- | ---: |
| Fresh SQL evaluations |7500 |
| Accepted LLM proposals evaluated |369 |
| Valid-random fallback proposals evaluated |7131 (95.08%) |
| LLM requests |3000 |
| Duplicate-configuration rejection events |23083 |
| Invalid canonical query-plan rejection events |5396 |
| Parse/response-schema rejection events |115 |
| Responses at the configured output-token limit |106 |

Rejection events and evaluated proposals have different denominators. One
request can return several rejected candidates or fail parsing as a whole.
The invalid-plan events include wrong integer-group lengths, wrong join counts,
self-joins of an already merged component, unsupported operators and invalid
table/alias references. Sampled malformed responses repeat integer sequences
until the16384-token cap. A cap hit alone does not prove invalid truncation.

The95.08% fallback rate means that the LLM did not supply enough **valid, novel**
plans within the four-request limit. It does not mean95.08% were valid plans with
poor measured runtimes: rejection generally occurs before the SQL oracle.
The369 accepted LLM proposals include222 uncensored outcomes and3 sequential
incumbent improvements; random fill includes3837 uncensored outcomes and32
improvements. These are descriptive counts, not a randomized quality comparison:
sources have very different sample sizes and occur at different stages.

Also preserve the query retry-prompt policy in `code/batch.py`: new rounds can
reuse their first full prompt for all retries to enable KV reuse. In that mode
the in-memory rejection list changes but the repeated prompt does not receive
those new errors. This can contribute to repeated attempts; the journals do
not establish its causal effect. Changes to prompting must retain their own
identity and request-level provenance; do not relabel earlier trajectories.

On 29 December, the user requested explicit join-encoding rules in the prompt.
The amendment `query_aliases_explicit_v2_20261229` adds per-task allowed table/alias
pairs, the exact number of joins and integers, zero-based table IDs and one-based
aliases, component merging, inherited left representatives, full-tree completion,
operator IDs, semantic preservation, novelty and JSON-only output. Rules are
present in each newly constructed query prompt, not only in post-generation checks. The rules
match the production validator; they do not add a cross-join ban or weaken checks.

The [amendment capture](../migration/inventory/semanticopt-prompt-rules-v2.json)
records the updated files. Its source and deployment tools are preserved under the SemanticOPT
campaign's `operations/prompt_rules_v2_20261229/`. Its `policy.json` records the
previous identity, code hashes and per-task evaluation boundary. Newly constructed
requests include the rule version/hash; accepted proposals record the policy of
the **actual saved request**. Existing requests and completed/partial batches keep
their original messages and results. A saved legacy request replayed after rollout
is labelled legacy, not v2. This creates a mixed-policy continuation; compare the
policy segments separately rather than treating them as a clean prompt ablation.
The December audit above concerns the original implicit-rule policy.

The model, 50+750 budget, initialization, SQL timeout, fallback, validator and
retry-prompt reuse policy stay fixed. The envelope check uses the local tokenizer
and all 2,500 initialization plans; it performs no model inference or SQL calls.
The tests cover real codec validity (including repeated aliases and independent
branches), unchanged peptide prompts, and legacy/new request replay.

Reproduce this audit from restored journals, without inference or SQL execution:

```bash
python plots/audit_semanticopt_proposals.py \
  --campaign /root/data/cys/baseline/campaigns/semanticopt_online_query_base50_qwen35_20261228 \
  --output /tmp/semanticopt-proposals.json
```

## Launch and restore map

These are entry points on a **prepared destination**, not commands to rerun on
the active source host. Restore dependencies and models, change host allocations
and endpoints, recreate service credentials, and audit uncertain in-flight SQL
or oracle receipts before admitting work. Do not copy historical PIDs as owners.

| Campaign | Entry points and durable state |
| --- | --- |
| Continual FSBO | `code/control.py {gpu,forwards,host,training,scheduler}`; domain/base recipes, `config.json`, cohort completion receipts, training manifests and weights. `--host`, `--domain`, `--after-group` select the role. |
| Cumulative BOLT | `overnight/controller.py --interval 60`, `overnight/stages.py`, `overnight/train.py`, `overnight/generate.py`; per-cohort evaluation/runtime code and `COMPLETE_AND_BACKED_UP.json`. Restore parent generation manifests as well. |
| Base SemanticOPT | `operations/runtime.py {services,broker,start-hosts,host,task,status}`, `operations/finish.py`; `recipe.json`, identity/policies, raw LLM requests, observation journals and physical DB leases. Later expansion/recovery scripts are preserved alongside the initial deployment. |
| Peptide RGPE | `code/manage.py {gpu,tunnel,queue} --host HOST`, `code/controller_dispatch.py`; `code/fit5_launch.py`, pinned `rgpe/recipe.json`, model snapshots and oracle receipts. |
| Author query BOLT | `campaign_queue.py`, `task.py`, `code/`; warm50 generation, recipe/pins, task journals and completion records. |
| Peptide warm250 BOLT | `code/services.py`, `code/start_host.py HOST`, `code/task.py`; exact saved initialization, mutable task VAE banks, proposal RNG and checkpoints. |
| Query RGPE | `launch.py`, `runner.py`, `model.py`, `screen_initialization.py`; pinned Bao starts, source bank, selected source IDs, weight history and task journals. |

Source copies retain scientific hash checks. Changed shared helpers are recorded
with both old/new hashes in the capture report; use the older Git revision and
matching artifact receipts when reproducing a historical version. Symlink targets
are dependencies; restore them rather than treating them as optional directories.

## Budgets, provenance and limitations

- Separate proposal slots, distinct fresh oracle calls, cached duplicates,
  initialization rows, recenter calls, infeasible outcomes and censored SQL.
  “800” above is an observation budget, not800 acquisition rounds.
- Query shared random initialization has one recorded exception:
  `CEB_11B63` initialization was retried with a100-second timeout. The original
  50-second receipts are superseded and retained in the campaign operations.
  This is a timeout override, not100 initialization points. The subsequent
  SQL acquisition timeout remains50seconds. Consumers reuse the saved provenance.
- Continual FSBO and cumulative LLM learning use completed earlier test cohorts
  as adaptation data. Label this sequential-transfer setting separately from
  frozen independently evaluated held-out baselines.
- Peptide RGPE resumed77 partial legacy trajectories with a changed method;
  six completed old-method tasks stay at the old root. Preserve legacy prefixes
  and method boundaries in aggregate tables. This is not a clean fresh ablation.
- Author query BOLT versus VAE80 changes initialization as well as VAE identity;
  its historical comparison does not isolate a VAE-only causal effect.
- Preserve resource failures, SQL censoring, host/storage/runtime provenance,
  and ambiguous requests. A task failure should isolate that task; unknown
  oracle outcomes must not be silently replayed.
- Plot measured best-so-far query runtime or feasible predicted peptide MIC,
  with matched cohorts, budget axes, source/fallback fractions and average ranks.
  Show cohort summaries for online methods. Older held-flat extrapolations and
  partial cohorts must remain labelled; predicted MIC is not a laboratory result.

## Code and artifact split

GitHub contains source, prompts, scientific recipes, environment references,
tests, launch/recovery tools, analysis builders and small provenance tables.
Full histories and raw inference output belong in the public
[`shansoround/discrete-domains-results`](https://huggingface.co/datasets/shansoround/discrete-domains-results)
dataset. Model weights use separate model repositories. Link immutable revisions
and hashes, not just a moving `main` branch.

The [query input bundle](QUERY_CAMPAIGN_INPUTS.md) now supplies the exact frozen
starting pool, per-cohort additional20 pools, service manifests and other JSON
pins for the author200 BOLT baseline and online query cohorts2–4. Use the
revision-pinned `migration/query_campaign_inputs.py restore` command rather than
regenerating missing starts. The source-only exporter still intentionally omits
these measured/generated data pools from Git.

Every deployed online cohort checkpoint is a required reproducibility input,
even if it is not the last trained model. Recorded local checkpoints are **not**
proof of HF model publication: several automatic stage exports explicitly omit
weight tensors. The artifact catalog preserves that distinction. Large weights,
full observation pools, raw databases and runtime credentials remain outside Git.
