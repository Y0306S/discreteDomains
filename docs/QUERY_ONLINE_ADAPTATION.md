# Query online adaptation: VAE, FSBO and LLM

Updated 1 January 2027. The requested query method updates **all three learned
components between completed task cohorts**: the query VAE, the shared FSBO
prior, and the proposal LLM through ORPO followed by RL. The next cohort uses
the resulting compatible model bundle. Updating only the target GP, only FSBO,
or only the LLM does not implement this full method.

This document records the required combined protocol. The repository contains
the component implementations below, but this documentation update does not
add a coordinated three-component controller, launch query training, or establish
completed results for this method. Existing frozen-VAE runs retain their own
recipes and results.

## Existing implementations and the missing integration

| Version | VAE | Shared FSBO prior | LLM | Status of the combined method |
| --- | --- | --- | --- | --- |
| December continual FSBO | Frozen author checkpoint | Updated after completed cohorts, with source replay | No coordinated ORPO+RL update | FSBO-only adaptation |
| December cumulative warm-start + BOLT | Recipe-specific representation | Native target surrogate fitting | Cumulative warm-start SFT | Separate baseline; SFT is not ORPO+RL |
| Historical VAE80 query method | Offline adaptation on 80 source tasks, 64 training / 16 validation | Rebuilt for that representation | Historical selected proposal adapter | Not a three-component cohort update |
| Requested coordinated query method | Update after completed cohorts | Rebuild against the selected VAE using source replay and completed cohorts | ORPO+RL update using eligible earlier observations | Required protocol; coordinated execution remains to be implemented and validated |

The [adaptive FSBO search policy](QUERY_ADAPTIVE_FSBO.md) changes candidate
filtering, ranking and trust-region decisions. Its VAE80 checkpoint remains
fixed. That search policy does not itself train the VAE or the LLM.

## Cohort boundary and training inputs

Use one pinned order of the same 200 query test tasks, divided into four disjoint
cohorts of 50. The manifest must identify the selected existing order explicitly;
the independent historical controllers' task orders are not interchangeable.
Evaluate cohort one with the declared initial bundle, update after cohorts one,
two and three, and use each accepted bundle only on subsequent cohorts. A final
post-cohort-four training export, if requested, is separate from these results.

An update may use original source-training data and durable observations from
completed earlier cohorts. Preserve the fixed original source-validation tasks
and their split. Future-cohort outcomes and the validation tasks must not become
gradient-training data. A cohort's scores remain attributed to the model that
actually produced them, even after those observations become adaptation data.

Keep the selected query recipe's exact starting pool, evaluation budget, batch
size, SQL timeouts and random-valid fallback policy. An 800-observation budget
is not 800 acquisition rounds. Recipes using 50 starts plus 750 proposals and
older recipes using 30 plus 770 remain distinct. Re-encoding a saved observation
does not require executing its SQL again or spending another evaluation slot.
Preserve censored, infeasible, duplicate and resource-error labels separately;
only eligible exact runtimes become exact GP targets or measured preference
labels.

## Update and promotion sequence

1. **Freeze the completed prefix.** Verify all cohort completion receipts and
   hashes, export eligible measured plans and outcomes, and record the source
   replay set. Record component-specific selection rules instead of assuming
   VAE reconstruction examples, GP labels and LLM preference pairs are identical.
2. **Train and validate the query VAE.** Use training-side plan data with source
   replay. Keep the query grammar, join/alias/operator constraints and canonical
   validator. Check finite losses, held-out reconstruction/target diagnostics
   and valid decode yield on fixed source-validation fixtures. Record each loss's
   definition and direction; VAE reconstruction loss is not query runtime. Retain
   the parent if its pinned acceptance criteria are not met. Epochs, learning
   rate and acceptance thresholds must be frozen in the new recipe before launch;
   the peptide retrain interval and its thresholds do not silently apply here.
3. **Re-encode and rebuild FSBO.** After selecting the VAE, encode all source
   replay plans, completed-cohort plans and validation plans with that exact
   checkpoint. Recompute the matching normalization and rebuild the shared FSBO
   model in those coordinates. The established continual FSBO schedule is
   100,000 episodic Adam updates, learning rate 0.001 and batch size 50; pin this
   explicitly in the new query recipe. When the VAE changes, do not continue a
   fitted target GP using its old latent observations. Refit target models from
   matching re-encoded observations. Validate predictive NLL with fixed support
   and query plan IDs, and verify save/reload and checkpoint identity.
4. **Update the proposal LLM through ORPO then RL.** Build measured preference
   pairs and eligible rollout contexts from the completed prefix, following the
   query ORPO/GRPO implementation. Preserve its explicit query constraints,
   tokenizer/chat template, sampling and duplicate handling. Record the base,
   parent adapter, training inputs and optimizer policy. Query initialization
   via a separate warm-start model needs its own declared checkpoint and training
   rule; the cumulative warm-start SFT baseline does not substitute for this
   ORPO+RL stage. Any new SQL calls for RL receive separate training budgets and
   receipts, rather than being hidden in the next cohort's evaluation totals.
5. **Promote a compatible bundle and evaluate the next cohort.** Require completed
   training/validation receipts, exact model hashes, real VAE encode/decode and
   SQL canaries, and exact adapter loading. VAE and FSBO promotion is atomic:
   a VAE from one update cannot be paired with a surrogate or normalization from
   another. If the candidate pair fails its gates, retain the previous validated
   pair and record that fallback. Compare parent and candidate pairs on the same
   validation observations in their respective matching coordinate systems.
   Failed LLM validation likewise retains the previous LLM checkpoint. An update
   attempt is not evidence that any candidate was accepted or improved runtime.

VAE/FSBO training must follow that dependency order; LLM training can run in
parallel when resources permit. The next cohort waits for explicit outcomes from
all three stages. Keep the accepted bundle fixed throughout that cohort. Optional
within-task VAE adaptation is a separate experimental setting with its own
rollback/recentering policy, not an implicit part of this protocol.

Keep the historical retrieval encoder and its GP bank separate from the
optimization VAE. Updating the optimization representation does not authorize
using new latent features with old retrieval GPs. Any retrieval-bank update needs
its own matching encodings and manifest.

## Code to reuse when implementing the controller

Paths below refer to preserved source directories under
`snapshot/root/data/cys/baseline/campaigns/`. Restore the original layout before
running components; these historical entry points do not implement the combined
protocol by themselves.

| Component | Preserved source |
| --- | --- |
| Query VAE training, source re-encoding, FSBO rebuild and promotion | [`query_our_fsbo_vae80_test200_20261117/training/`](../snapshot/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/training/): `train.py`, `gpu_reembed.py`, `pipeline.py`, `promote.py` |
| Continual FSBO source replay, checkpoint validation and cohort barriers | [`fsbo_continual50_random50_query_peptide_20261208/code/`](../snapshot/root/data/cys/baseline/campaigns/fsbo_continual50_random50_query_peptide_20261208/code/): `train.py`, `scheduler.py`, `common.py`; its current VAE remains frozen |
| Query ORPO data, rollout collection, GRPO training and validation | [`query_our_orpo_rl800_20261112/code/`](../snapshot/root/data/cys/baseline/campaigns/query_our_orpo_rl800_20261112/code/): `build_query_data.py`, `ml_orpo_train.py`, `collect_rollouts.py`, `train_grpo.py`, `validate_training.py`, `run_pipeline.py` |
| Query execution, proposal journals and optional adaptive FSBO search | [`query_our_fsbo_vae80_test200_20261117/batch_code/`](../snapshot/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/batch_code/): `method.py`, `backends.py`, `query_protocol.py`, `adaptive_fsbo_backend.py` |

## Required artifacts and reporting

Each handoff records the completed task prefix and observation cutoff; training
and validation IDs; input hashes; initial and selected VAE, FSBO, normalization,
LLM base/adapter and warm-start identities; frozen retrieval identities; complete
training configuration; validation metrics; acceptance/fallback decisions;
resume state; and the next cohort's immutable evaluation recipe. Pin model and
data revisions on Hugging Face, not only repository names. Preserve every bundle
actually deployed, not just the final update.

Report cohort-specific convergence and average ranks, matched evaluation
budgets, LLM/random-fallback fractions, and VAE/FSBO/LLM training time separately
from SQL evaluation time. Earlier-cohort adaptation makes this a sequential
transfer experiment; its later-cohort results must not be described as a frozen
model evaluated independently on all 200 held-out tasks.

GitHub holds the source, protocol and manifests. Hugging Face holds weights and
full results, with verified immutable revision/hash receipts as described in
[MODELS.md](MODELS.md) and [RESULTS_PUBLICATION.md](RESULTS_PUBLICATION.md).
