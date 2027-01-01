# Stock Qwen + frozen FSBO query recovery

This is the January 1 recovery experiment for the missing half of the stock
Qwen query campaign. It supplies the measured source histories needed before
query cohort-1 ORPO/RL training. **It runs evaluation, not ORPO/RL training.**

The restored campaign directory is:

```
/root/data/cys/baseline/campaigns/query_stock_qwen_fsbo_missing100_authorvae_20270101
```

Its complete source is under that path in `snapshot/`. The campaign-specific
[inventory](../migration/inventory/query-stock-recovery-20270101.json) records
source hashes, external dependencies and archive provenance. The main source
inventory and normal migration restore tool include these additions.

## Existing results and the missing cohort

The immutable results source is dataset
`shansoround/discrete-domains-results`, revision
`c25e70941fec4eb389e98bea188cde3524b7c360`, prefix
`additional-experiments-20261217/query-stock-qwen-fsbo-100-20261217`.
Use `HF_ENDPOINT=https://hf-mirror.com` where direct access is unavailable.
The gzip observations file SHA-256 is
`7276993213e496e70e9f4217eb36ab2faa3bae2ed9e5a7c525f7fdb8a30779ea`.

The export contains **100 completed queries ×800 observations =80,000 rows**;
its launch manifest planned200. Every exported history belongs to one host.
The other host's results were not found in the audited HF tree and that host
was unreachable. This establishes missing accessible results, not that its
original jobs never finished. All80,000 exported plans passed strict validation;
32,890 observations are censored.

The fixed first50 query tasks are the existing order in
`bolt_online_cumulative50_qwen35_20261222/task_order.json`, query cohort0.
Thirty have complete exported stock-Qwen histories. The20 missing histories
are first in this recovery recipe; all100 missing tasks are included.
`recipe.json` records the full first50 order and priority20 explicitly.
Do not substitute BOLT/LOLBO or SemanticOPT histories, silently train on30,
or treat the readiness flag as evidence that ORPO training has launched.

## Scientific identity

| Component | Required identity |
| --- | --- |
| Warm start and proposal LLM | Official post-trained `Qwen/Qwen3.5-9B`, no adapter; not `Qwen3.5-9B-Base` |
| Author VAE | `CEB_64_author.ckpt`, SHA-256 `83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1` |
| Source-trained frozen FSBO | `query_transfer_train800_20261106_v1/fsbo/weights`, SHA-256 `a7eddba4ba1de5b52904a6dcdf5589578643b6ae39774f475886c18882900e22` |
| Budget per task | 30 newly measured starts +77 frozen batches ×10 =800 observations,80 global rounds |
| Warm completion | At most50 LLM generations for30 unique plans, then labelled random-valid proposals |
| Optimization completion | At most20 LLM calls per batch; FSBO fills shortfalls, then bounded labelled random-valid completion |
| Oracle | PostgreSQL IMDb/pg_hint_plan;50-second timeout; censored results excluded from exact GP targets/incumbents |
| Adaptation | No retrieval or online representation/FSBO checkpoint updates; the target GP adapts to that query's observations |

Both stages use the native no-thinking template. Prompts include SQL, aliases,
join count, operator choices and component-merge rules. A token grammar enforces
structural JSON/join validity; strict parsing and canonical novelty checks still
run afterwards. A whole proposal batch is fixed before any of its measurements
are exposed to the next batch. Random fallbacks are measured and labelled;
invented measurements and historical score reuse are prohibited.

Each FSBO selection starts a native TuRBO region at the current incumbent. It
does not preserve a region-width state across separate FSBO selections. The
candidate pool is5000 with at most five VAE decode attempts. The frozen FSBO
checkpoint still undergoes normal task-specific target fitting; it is not a
new source-training run. Inspect `code/backends.py` for this distinction.

This is a fresh recovery experiment with new journals, explicit constrained
generation and a recorded current resource profile. It does not restore the
unreachable machine's RNG or in-flight state. Do not present its hardware
timings as measurements from the archived host.

## Restore the destination

Follow [MIGRATION.md](MIGRATION.md) to verify and restore the source layout.
Preserve the absolute paths or migrate them consistently before freezing inputs.
The source tree must be shared at the same path on controller and CPU hosts;
`/dev/shm` and `/proc` remain host-local. SSH must support the allocation's host
aliases, noninteractive access, and reverse localhost port forwarding.

Restore the three model bundles described in [MODELS.md](MODELS.md):
`qwen35-9b-exact-base`, `query-author-vae`, and `query-frozen-fsbo`.
These names are artifact identities; use their publication receipts to identify
the uploaded revisions. Verify the four actual base shards against
`assets/base_weight_identity.json`, not a legacy warm-start shard list.

One additional external file remains required by the inherited FSBO dependency
pins, even though this campaign generates its own warm starts:

```
/root/data/cys/logs/query_train800_author_fixed_20261004/native/initialization_data/ceb_3k_bao_initialization.csv
SHA256 caaec38f3f68684ba2494c165f70c41107a396d4ceea1565c716efbeb37ee375
```

Transfer this26MiB file from the source machine to the same path. Model weights,
that CSV, database data, runtime journals and completed histories are external
artifacts, not Git source. The five-row training-only canary fixture is included;
no full train800 result archive is required just to run the model canary.

Rebuild the `bolt_clean_venv`, `bl_fsbo_exact`, and
`taskset_qwen35_fast_20261030` environments from `environments/`. The GPU
environment includes its fast-kernel/direct-install dependencies. Keep the
entire stock model on CUDA with the installed loader. The query environment,
not the GPU-only environment, supplies the SQL driver and runs the unit tests.
Supervisor4.3.0 is an additional small operational dependency:

```bash
cd /root/discreteDomains
QUERY_PY=/root/data/cys/envs/bolt_clean_venv/bin/python
$QUERY_PY migration/query_stock_recovery_dependencies.py
cd /root/data/cys/baseline/campaigns/query_stock_qwen_fsbo_missing100_authorvae_20270101
$QUERY_PY -m pip install --target operations/vendor supervisor==4.3.0
$QUERY_PY operations/prepare.py init
```

The dependency helper validates the recorded versions and recreates the five
package links from the restored query environment; it does not copy old venv
binaries. Run it on each CPU host too if the environment paths are not shared.

Provision healthy PostgreSQL lanes using the existing PostgreSQL specification
and the oracle's IMDb/index/pg_hint_plan inputs. `allocation.json` captures seven
RAM-backed lanes on each of LLMOptimizer4 and5, ports24800–24806, with five CPU
affinities per lane. Those addresses and RAM directories must be replaced for
the destination; captured files do not create databases. Each lane requires its
own data directory and RAM temporary tablespace. Do not share a running
PostgreSQL data directory between processes. Do not copy the source's damaged
disk templates; the recovery run deliberately uses independently checked RAM
instances. The abandoned disk-copy helper is excluded from this publication.

Edit `allocation.json` and `deployment.json` before running preflights.
`deployment.json` controls the Python paths and GPU/CPU placements: the captured
profile has four LLM replicas on four A800s and two small author-VAE services.
Ports22100–22103,22110,22120,22121 are reserved by this runner. The controller
provides SSH reverse tunnels for broker/VAE access from the CPU hosts. Change
service port constants consistently if these ports are unavailable. Generate
new service credentials with `prepare.py init`; never copy an old token or
process/lock receipt. A topology change requires fresh resource receipts.

## Validate, freeze, launch

Run the following on the controller; the SQL checks execute on the CPU hosts.
The services may take several minutes to load before the model preflight.

```bash
export PYTHONPATH="$PWD/query_deps"
$QUERY_PY operations/weight_preflight.py
$QUERY_PY operations/start_services.py
$QUERY_PY operations/test_preflight.py
$QUERY_PY operations/model_preflight.py
ssh LLMOptimizer4 "$QUERY_PY $PWD/operations/remote_preflight.py --host LLMOptimizer4"
ssh LLMOptimizer5 "$QUERY_PY $PWD/operations/remote_preflight.py --host LLMOptimizer5"
$QUERY_PY operations/prepare.py freeze
$QUERY_PY operations/control.py start
```

The model check validates actual generations from all four replicas and a real
FSBO fit/posterior/author-VAE decode. SQL canaries use training taskCEB_10A19;
they do not spend held-out evaluation budget. Source tests cover batching,
800-observation accounting, bounded warm completion, resume without duplicate
measurements, grammar validity, safe pause, and ambiguous SQL protection.
Preflight receipts must be generated on the destination. Reference validation
in the Git inventory is historical evidence only. Freeze pins code, scientific
configuration, dependencies, models and the newly checked resource profiles.

```bash
$QUERY_PY operations/control.py status
$QUERY_PY operations/control.py pause
# After workers drain, a later explicit resume reuses their journals.
$QUERY_PY operations/control.py resume
```

Supervisor restarts an unexpectedly exited controller. The controller recovers
dead service processes/tunnels and CPU-host managers; each manager restarts
exited workers. Task failures create `tasks/TASK/error.json` and leave other
tasks eligible. Unknown in-flight SQL is held for inspection and is never
blindly replayed. Review a held task's error and journal before removing its
hold; automatic recovery cannot establish an ambiguous measurement's outcome.
This does not provide reboot recovery for RAM databases or guarantee recovery
from every live-but-unhealthy service condition.

`status.json` reports archived100 plus new completions, fresh measurements,
held tasks and first50 source readiness. Read individual `progress.json` files
for per-query stage/count and logs for current errors. `complete.json` contains
exactly800 rows and77 optimization events. Preserve SQL journals alongside
results if moving a partially completed experiment. The controller currently
does not launch ORPO training or automatically publish new histories to HF.
