# Query comparison: 200 completed BOLT queries

2026-11-30T10:14:47.669134+08:00

At 800 total evaluations, LLM + FSBO wins 117 queries; BOLT / LOLBO wins 71; ties 12.
LLM + FSBO reduces summed best runtime by 7.163% relative to BOLT / LOLBO.

- All 200 held-out queries are complete for both methods; no completion-selected subset.
- Our method is ORPO + retrained VAE80 + freshly trained source FSBO; RL is disabled in this evaluation.
- Both methods use identical 30 saved warm measurements and 770 further counted evaluations per query.
- Only uncensored measured runtimes improve incumbents; timeouts remain counted slots.
- Normalized summed runtime: sum query incumbents first, then divide by the shared sum of Bao49 best runtimes for these same queries; lower is better. This matches the reference convention of the previous completed-method plots.
- Mean normalized score: pool uncensored runtimes from both methods through 800 slots within each query, discard the slowest floor(20%) only to set the upper normalization bound, use the pooled minimum as the lower bound, clip (upper-incumbent)/(upper-lower) to [0,1], then average equally across queries. Bounds are retrospective, fixed across the curve and specific to these two methods.
- Paper-style summed aggregation is used with an explicit Bao49 denominator; the paper does not specify its exact normalization denominator.
- Current BOLT continuation runs the LOLBO optimizer. Historical standalone LOLBO is a separate experiment.
- This BOLT continuation includes the authorized random valid unique fallback on 9 tasks: 474 of 154000 continuation slots. It is an amended run, not an unmodified upstream BOLT run.
- Mean rank is paired across these two methods at every budget; equal runtimes receive rank 1.5.
- Primary measured curves are unsmoothed step plots, matching the previous comparison. A separate display uses the same causal trailing 20-evaluation average on both methods; all statistics use unsmoothed values.
- SQL execution dates, host contention and storage conditions can differ; one saved run per method, no uncertainty bands.
- Running campaign journals are read only; no unfinished query is extrapolated.

Outputs: query_convergence.png/.pdf/.svg (seconds and paired average rank), query_convergence_smoothed.png/.pdf/.svg; normalized_score.png/.pdf/.svg; normalized_summed_runtime.png/.pdf/.svg; per_query.csv, convergence.csv, normalization_bounds.csv, summary.json, curves.npz, row_digests.json.
Refresh with python3 build_report.py.
