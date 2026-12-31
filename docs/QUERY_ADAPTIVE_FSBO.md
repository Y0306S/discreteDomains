# Adaptive query FSBO

The optional query search policy starts at length 0.8, decodes bounded candidate
pools before ranking, rejects invalid/repeated canonical plans, re-encodes the
retained plans, and ranks their actual features with FSBO joint posterior samples.
The selected plans are executed directly; no second stochastic decode is used.

Implementation is in
`snapshot/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/batch_code/`:

- `adaptive_fsbo_policy.py`: bounded radius probes and measured-outcome feedback.
- `adaptive_fsbo_backend.py`: VAE encoding/decoding and FSBO acquisition adapter.
- `method.py`: journal integration, including proposal replay and atomic feedback.
- `stage_adaptive.py`: prepare a new paused variant using verified frozen starts.
- `test_adaptive_fsbo.py`: CPU policy, backend, staging and recovery regressions.

This is a new policy implementation, not a newly evaluated optimization result.
Its representation is fixed during evaluation. The separately requested
[query online adaptation protocol](QUERY_ONLINE_ADAPTATION.md) updates the VAE,
FSBO and ORPO+RL LLM between cohorts; enabling this adaptive search policy alone
does not perform those training stages.
Historical recipes omit `adaptive_fsbo`, so they retain the original fixed-width
proposal path. Existing optimization journals cannot silently enable/disable the
new policy. The code remains opt-in after restore; committing it does not launch
an experiment or modify the completed live campaign.

## Default settings

| Setting | Behavior |
| --- | --- |
| Initial length | 0.8 |
| Length bounds | 0.1–1.6 |
| Candidate pool | 128 latent points per radius probe |
| Decoder budget | At most three pools per FSBO call; at most 384 returned decodes |
| Raw decoder budget | Existing service allows at most 52 raw samples per returned row; default call ceiling is 19,968 raw samples, including retries |
| Failure response | Five non-improving blocks of ten actual FSBO evaluations nominate halving |
| Success response | Three improving blocks of ten actual FSBO evaluations nominate doubling |
| Improving block | Best uncensored FSBO runtime is at least 1% below the global incumbent at block entry |
| Adjustment cooldown | Ten actual FSBO evaluations after an adopted width change |
| Exhausted neighborhood | At the floor after stagnation, or after three underfilled calls, rotate among up to three fast distinct measured canonical plans |

These thresholds are provisional experiment settings. Length L means center ±4L
in a perturbed raw latent coordinate; about 20/64 coordinates are perturbed.
There is no 75% query similarity gate. Candidate count and region width are
separate settings. `--pool-size 5000` explicitly tests decoding 5,000 points per
probe, in service-sized chunks; this can be much more expensive than the default.

## Decoder and outcome decisions

Probe half the length if more than 50% of returns are invalid/fallback. Probe
double if at least half of valid returns repeat known or within-pool plans.
If fewer than twice the requested batch size are unique, neighboring probes are
also eligible. Use paired Sobol directions, sparse masks and decoder seeds across
radii. Each call adopts at most one factor-of-two width change.

A decoder-driven neighbor must supply at least the requested number of plans,
at least 20% more unique valid unseen plans than the current pool, and at least
two additional plans. Choose the largest qualifying yield; break ties using
fewer raw decoder samples. An outcome-driven neighbor only needs enough novel
valid plans to fill the requested batch: contraction need not maximize novelty.
If no probe qualifies, hold. Consume rejected outcome nominations so repeated
requests need new evidence. Decoder yield decisions take priority over outcome
nominations. Record each probe and the decision in the journal.

Each radius's novelty count excludes measured history and within-pool repeats.
Pool union deduplication then ensures the same plan discovered at several radii
is ranked only once. Use accepted plans from the bounded probe union for the
current acquisition, even when a probe does not determine the next radius.

Validation guarantees valid, distinct admitted plans against the saved history
and the current batch. It cannot guarantee a full novel batch or completion of
SQL within the cap. An explicit shortfall uses the existing labelled random
fallback; invalid plans never pad a batch. Posterior selection uses unique plan
row IDs, including when different plans have equal encoded features.

Timeouts count as non-improving FSBO outcomes. Resource errors spend evaluation
slots but do not supply algorithmic failure labels. Partial FSBO calls accumulate
toward ten outcomes. Other arms never receive FSBO success/failure credit. Their
incumbent improvements reset the local feedback episode. A new FSBO incumbent
can move the center while retaining its outcome streak. Center rotation resets
local feedback and preserves length. The three-center fallback currently uses
distinct canonical plans, not a calibrated join-tree distance metric.

The policy persists radius, center, partial outcome block, streaks, cooldown and
last committed round. A frozen proposal stores its proposed next region. The
optimizer commits that region and SQL feedback together with `optimization_state`
only after the full measured batch is durable. Resume reuses saved proposal and
measurement records. Changes to adaptive settings or policy/backend code hashes
are rejected on resume. Ambiguous SQL retains the existing refusal-to-replay rule.

## Representation and measurements

The current model pair is the fine-tuned **VAE80**, with 64 gradient-training and
16 validation source tasks, and its matching FSBO weights/normalization. The
broader task split is 800/200. The new policy does not claim an 800-task VAE
retraining. Staging verifies checkpoint and dependency hashes; the adaptive
backend verifies serving VAE checkpoint identities. Retrieval keeps its separate
original encoder and cache.

Exact encode→decode reconstruction is not required: ranking uses the actual
canonical plan's encoded features and execution uses that retained plan. Useful
encoding geometry still matters. The journal records proposed coordinates,
canonical selected plans, accepted/rejected returned rows, decoder retries on
accepted rows too, pool yield, raw-sample count, model identities, radius probes,
shortfall and committed feedback. The existing decoder API does not expose all
intermediate raw plans, so these counts do not establish first-draw validity.

No learned timeout predictor is added in this change. The objective GP continues
using exact uncensored runtimes; timeouts are not inserted as exact 50-second
targets. Test timeout-aware acquisition separately after the search ablation.

## Prepare a separate experiment

Restore the repository on the intended server and provision the matching models,
native dependencies and inference services as described in the migration guide.
Do not run controllers from `snapshot/`. Then run the restored staging helper:

```bash
/root/data/cys/envs/bolt_clean_venv/bin/python \
  /root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/batch_code/stage_adaptive.py \
  --destination /root/data/cys/baseline/campaigns/query_our_fsbo_adaptive_20261202
```

The destination must be new. The helper copies code/configuration and the verified
30-measurement frozen starts, adjusts their new recipe identity and records their
source provenance. It copies no optimization journals, starts no processes and
leaves `PAUSE` in place. Shared resource addresses remain explicit inherited
inputs. The historical recipe and warm observations are preserved.

Before launching, allocate resources for the variant and run training-query
live integration/preflight checks with its own evidence. Existing controller
preflight gates intentionally remain in force; staging does not fabricate a
passing live test. The existing recovery/watchdog is not redirected by this
helper. No new SQL or GPU experiment was launched by this implementation.

## CPU validation

Run from the implementation's restored or repository directory:

```bash
/root/data/cys/envs/bolt_clean_venv/bin/python -m unittest \
  test_adaptive_fsbo test_fsbo_batch test_batch test_retraining test_query_resources -v
```

The native query dependencies/workload and installed Torch environment are needed
for integration fixtures. These checks use fake inference/SQL results, real
canonical workload fixtures and temporary SQLite journals. They do not measure
decoder throughput, live model quality or optimization convergence. Keep fixed
0.8 as the control; validate the thresholds and pool budgets on training queries
before interpreting a new held-out comparison.
