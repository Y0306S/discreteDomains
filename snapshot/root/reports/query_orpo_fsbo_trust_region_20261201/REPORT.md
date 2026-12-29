**Assessment — 1 December 2026**

Scope: the completed query ORPO + VAE80 + FSBO campaign, with the peptide feasible-search experiment as the comparison. RL was disabled. I read all 200 completed query journals, checked the actual batch wrapper and its imported TuRBO/model/decoder implementations, and reconciled aggregate counts against the independent 30 November acceptance audit. This investigation made no inference, training or SQL requests and changed no campaign code or results.

The combined method is a useful baseline, but the present query trust region is not an adaptive region. The clearest improvement opportunity is to make the search respond to decoded plan quality, novelty and measured outcomes. A smaller universal radius or a higher feasibility percentage alone is not an adequate objective.

**What the completed results establish**

The saved BOLT comparison covers all 200 queries, identical 30-point warm starts and 800 total evaluations. ORPO + FSBO has 7.163% lower summed final best runtime, with 117 wins, 71 losses and 12 ties. This is one historical trajectory per method with different execution conditions, not a controlled estimate of the effect of FSBO or its radius.

New measurements exclude the 6,000 warm observations:

| Actual source | New measured plans | Uncensored runtimes | Completion rate | Plans beating the prebatch incumbent |
| --- | ---: | ---: | ---: | ---: |
| ORPO LLM | 40,074 | 37,548 | 93.70% | 1,216 (3.034%) |
| FSBO | 87,088 | 53,130 | 61.01% | 121 (0.139%) |
| Random fallback | 26,838 | 11,009 | 41.02% | 1 (0.0037%) |

Every proposal in a batch is compared with the same incumbent entering that batch. Thus several plans in one batch can count as improvements; these are not sequential incumbent-update counts. Considering only the best improving plan in each batch gives 685 winning LLM batches, 112 FSBO batches and one random batch. The first occurrence of the final best plan comes from the LLM on 134 queries, FSBO on 41, and the warm start on 25. Ties are assigned to the first observation. These are descriptive attributions, not causal arm comparisons: arm selection, timing and fallback allocation differ.

FSBO completion remains almost unchanged between slots 31–400 (60.57%) and 401–800 (61.27%). Per-query FSBO completion ranges from 1.55% to 93.25%, with a median of 61.15%; this variation argues for per-task diagnostics rather than a universal health threshold. Of 33,958 censored FSBO observations, 33,913 are timeouts and 45 are query resource errors. The bottleneck is predominantly timeout risk, rather than recorded resource failures. The random fallback is weak in this trajectory, but eliminating it would change the trajectory and could remove useful coverage; the final-only counts do not establish that it has no indirect value.

**“Feasibility rate” needs several denominators**

| Metric | Completed query result | Meaning |
| --- | ---: | --- |
| LLM format/plan validity, including duplicates | 156,228 / 181,779 = 85.94% | Production strict validation passes |
| LLM valid and novel acceptance | 40,074 / 181,779 = 22.05% | Useful new plans after duplicate rejection |
| FSBO returned-decode acceptance | 87,088 / 327,360 = 26.60% | After internal retries, canonicalization and novelty checks |
| FSBO requested-slot fill | 87,088 / 113,926 = 76.44% | After at most five acquisition batches |
| FSBO SQL completion | 53,130 / 87,088 = 61.01% | Accepted plans with uncensored runtimes |

Do not multiply these rates into a model-wide success probability: requested slots can have several attempts, and the denominators refer to different stages. All executed plans passed structural admission; that does not guarantee fast execution. The 17.43% random share of new measurements must remain labelled as fallback.

Of the 240,272 rejected FSBO returns, 229,447 are decoder fallback returns and 10,825 are additional valid duplicates. The decoder resamples cross-join plans at the same latent coordinate, up to 51 retries before returning a known fallback. Rejected returns alone record 11,792,818 retry samples, in addition to their initial samples; accepted returns may incur additional retries not retained in the accepted diagnostics. Consequently the 26.60% figure is not raw first-draw decoder validity. A large part of the cost is hidden behind apparently small returned batches.

**The current query width never shrinks or expands**

The production batch path is `batch_code/method.py → batch_code/backends.py:FSBO.__call__`. On every call it:

1. Takes only uncensored observations, encodes their executed canonical plans, and refits the target FSBO model.
2. Constructs a new local `TurboState(dim=64, batch_size=count, best_value=...)` with default length 0.8 and zero counters.
3. Generates and ranks 5,000 latent candidates, decodes only the selected slots, rejects unusable returns and retries up to five times.
4. Returns plans and diagnostics. It never calls `update_state` or persists the region.

The center follows the best uncensored observation because each call rebuilds X/Y from current history. The width remains 0.8 for every retry and subsequent call. Updating the LLM/FSBO arm selector after SQL does not update this region.

There is a different `FSBOEngine` in `tools/query_fsbo_eval.py` that persists a region and calls `update_state` in `tell`. The batch campaign imports utilities from that module but does not use that engine. Its recipe string still says `peptide_TuRBO_incumbent_center_and_width_updates`, which overstates the behavior of this batch wrapper. A future variant should record the actual policy explicitly. The audit verifies the imported model/TuRBO files against their recipe hashes; the batch wrapper is separately hashed. Width behavior is inferred from the inspected implementation, not historical radius telemetry, which was not saved.

In the actual generator, length 0.8 means a raw decoder-coordinate half-width of 3.2, with about 20 of 64 coordinates perturbed. It is not a box of width 0.8 in normalized [0,1] space, and is not a fixed number of join-tree edits. Raw candidates are normalized only when sent to the GP. Source normalization spans vary from 2.462 to 7.794 across coordinates, so the same raw movement has different normalized sizes. This is a geometry calibration issue, not proof that clipping to source min/max would improve search.

A second issue mirrors the peptide diagnosis: acquisition ranks proposed raw latent points, whereas training observations represent the canonical re-encoding of the plans actually executed. Stochastic decoding and canonicalization can move between these locations. The present journals do not preserve enough accepted proposal coordinates to measure that displacement retrospectively.

Timeout observations are excluded from exact GP targets. This correctly avoids treating a 50-second censoring bound as an exact runtime, but the current proposal path has no separate model learning from these failures. It can keep selecting regions that previously timed out.

**What transfers from the peptide experiment**

The completed peptide feasible-search variant decoded the candidate pool before selecting its batch, checked the exact sequence constraint, halved length below 10% feasibility and doubled it above 50%, with at most three adjustments. It kept the chosen decoded sequences and avoided a second stochastic decode. Recenter scheduling and other behavior also changed, so the result is not an isolated radius ablation.

On the ten examined peptides, mean final predicted MIC fell from 27.1539 in the preceding rollback variant to 10.4592, with improvements on all ten. All 1,793 fresh acquisitions were feasible across 40,000 proposal slots; many proposals were cached, so 100% fresh feasibility does not imply high novelty or 40,000 new evaluations. This was one seed on a previously examined cohort, not evidence of generalization.

Transfer the mechanisms: inspect actual decoded candidates, retain their identity, measure novelty separately, and adapt geometry before spending expensive evaluations. Do not transfer the numeric peptide radius or 10–50% thresholds directly. Query structural constraints are cheap to check; query completion under 50 seconds is only known after SQL. A controller must distinguish these signals.

Decoding all 5,000 query candidates in every optimization round would produce 77 million returned candidates across this cohort before radius probes and internal decoder retries. Bounded candidate pools and raw-draw accounting are necessary; copying the peptide implementation literally could greatly increase inference cost.

**Proposed query policy**

First add a persistent, checkpointed region per task, updated once at each committed batch boundary. Store length, center identity, successes/failures, reason for each adjustment, model hashes and candidate accounting. Recovery must commit a measurement's feedback exactly once. A restart must not silently reset a stalled region to 0.8.

Use two adaptation signals:

| Observation | Proposed response |
| --- | --- |
| Many raw decodes violate structural constraints or exhaust cross-join retries | Probe a smaller nearby radius using paired latent directions |
| Most raw decodes are structurally valid but repeat observed plans | Compare a larger nearby radius and a different measured center |
| A pool supplies enough unique valid plans | Rank the actual plans and avoid further resampling |
| Fresh FSBO SQL repeatedly times out or fails to improve | Use measured feedback to contract or change center; learn timeout risk separately |
| Repeated improvements with healthy valid/novel yield | Allow bounded expansion and measure the yield of the expanded pool |

These are proposed responses, not universal monotonic laws. Decoder yield can be nonmonotonic. Probe adjacent radii with the same Sobol directions/masks and paired seeds, then prefer the radius yielding more unique valid unseen plans per decoder budget. Avoid shrinking on a single poor stochastic decode or expanding solely because valid duplicates inflate a feasibility percentage. Track hysteresis and explicit adjustment limits to prevent alternating shrink/expand decisions; choose their thresholds on training queries.

For a first bounded implementation candidate, decode pools of 128 returns with at most three total probes per FSBO call, respecting the existing service's 128-row limit. Calibrate against 256-return pools separately. These are pilot compute limits, not measured optima. Enforce a total raw-sample/retry cap too: the current service can perform 52 raw samples for one fallback return. Exhausted calls should return an explicit shortfall and preserve fallback provenance.

Canonicalize, strictly validate and deduplicate against the full measured history and within the pool. Re-encode the accepted canonical plans with the same VAE80 encoder and apply the matching normalization and source FSBO transform. Rank these features using the objective posterior and select the exact retained plans, with no second decode. This fixes the feature mismatch and avoids repeatedly optimizing different latent points that all execute the same plan. Compare it as a separate arm because it changes both pool size and acquisition behavior.

Keep several measured promising centers with distinct join-tree structures. Prefer the incumbent initially; change center on demonstrated novelty exhaustion, and test a small explicit exploration allocation separately. Do not impose a two/three-edit peptide constraint on query plans without evidence that a particular structural distance preserves useful query neighborhoods.

Add timeout awareness only after isolating the search changes. An initial model can predict completion before the fixed 50-second cap from all completed/timeout observations and the same plan features, with calibration checked by query/template. Keep resource errors in a separate category. Combine estimated completion probability with improvement potential, while retaining a bounded uncertainty/exploration allocation. A later censored-runtime likelihood can use the timeout lower bounds directly; do not insert 50 seconds as an exact GP target. Observed feasibility alone is insufficient if the policy becomes conservative and never improves the incumbent.

Finally inspect the selector separately. It uses `pucb_q='arm_best'`, which rewards improvements over each arm's own historical best, rather than directly comparing total runtime saved per allocated slot. Mixed batches can give arms different numbers of slots, while feedback uses each arm's best result. Its schedule also retains a denominator of 91 in a 77-round continuation. These are inherited choices, not demonstrated defects in the result. Evaluate global-incumbent improvement and cost-aware rewards in a later ablation, rather than changing selector and region together.

**Concrete staged experiment**

Stage 1: select 24 training queries stratified by template/join count, without using the 200 held-out outcomes. Use two already measured centers, three seeds, lengths 0.1/0.2/0.4/0.8/1.6 and 128 returns per combination: 92,160 returned candidates in total. Log first-draw validity, retries, exact structural acceptance, canonical changes, unique unseen yield, structural displacement, canonical re-encoding displacement and time. Cap raw decoder work explicitly. No SQL is needed for this decoder calibration; it cannot establish runtime improvement. Inspect available frozen VAE80 source embeddings before separately testing scale-aware geometry. The peptide optimum is not assumed.

Stage 2: run matched sequential optimization on eight training queries, three seeds, four arms, each with the same 30 warm measurements and 170 new SQL slots: 16,320 new slots. Reuse only genuinely available matching training initialization; do not relabel a different pool as the original BOLT30. Include every arm on each query/seed and retain timeouts in the budget.

| Arm | Change being tested |
| --- | --- |
| A | Current fresh-state width-0.8 batch wrapper |
| B | Persist state and apply native 10-success/32-failure feedback, with the same initial width and proposal path |
| C | B plus bounded decode-before-rank, exact plan filtering and canonical-feature ranking |
| D | C plus radius probes driven by valid/novel yield, using training-calibrated settings |

Arm B intentionally tests the minimal persistence fix. Its inherited tolerance of 32 failures may be too slow at this budget; do not silently retune it. Check contraction timing and run a separately labelled shorter-patience comparison if needed. Count only feedback from the actual FSBO candidates for local outcome adaptation; LLM improvements may relocate a center but must not be credited as FSBO success. Later compare patience measured in fresh FSBO evaluations, since fallback can request fewer than ten slots.

The primary criteria are feasible best runtime versus all counted SQL slots and versus elapsed time. Also report paired per-query ratios, summed runtime, win/loss counts, improvement magnitude, timeout rate, novelty, random fallback share, raw decoder work, target-fit cost and SQL time. Use query-clustered uncertainty summaries and report seed variability. Higher validity or completion without better best runtime/time is not sufficient. The 16,320 slots have a nominal 226.7-hour aggregate exposure at a 50-second cap before model/generation/overhead; this is a ceiling calculation, not a duration estimate or a launch authorization.

Stage 3: test timeout-aware ranking, multiple centers and selector changes as separate additions to the selected search policy. Extend source-query pilots to 800 slots to assess late convergence, then lock settings before a renewed 200-query comparison. The current 200 outcomes have already been inspected and should be disclosed as reused evaluation data. Keep VAE/source-FSBO weights, initialization, ORPO settings and SQL conditions matched wherever possible.

**Recommendation**

Prioritize persistent state and honest region telemetry, then bounded plan-first acquisition and valid/novel-yield adaptation. Timeout modeling is the next distinct improvement. The present method already performs well as a combined system, but its batch wrapper does not implement the shrinking/expanding trust region described by its recipe. The evidence supports investigating these specific changes; it does not yet identify an optimal query radius or establish a gain from a new controller.

Reproduce the read-only audit with `python /root/reports/query_orpo_fsbo_trust_region_20261201/audit.py`. Outputs are `audit.json`, `per_query.csv`, and `source_digests.json`. All 200 completion/size checks passed, arm totals match the 30 November audit, and available inspected recipe pins match. No sequential pilot has been launched.

Evidence: `/root/reports/query_bolt_vs_our_completed800_20261130/README.md`; `/root/reports/query_plan_validity_20261130/summary.json`; `/root/reports/peptide_train800_trust_region_20261121/REPORT.md`; `/root/data/logs/peptide_fsbo_feasible_search_20261122/README.md`, `RESULTS.md`, `ALL_METHODS.md` and `summary.json`; campaign sources and journal digests listed in this audit.
