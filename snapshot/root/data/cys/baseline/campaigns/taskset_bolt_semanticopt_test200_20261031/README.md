# TaskSet BOLT and SemanticOPT independent test runs

Both methods were launched on the frozen 200-task held-out split with seed 1. This campaign has separate task ledgers from the existing LLM+FSBO experiment.

BOLT generates ten new learned starts per task (temperature 1, 512 new tokens), then makes 90 LOLBO evaluations. Its CPU backend uses the ML settings: n_init=10, batch=10, initial GP epochs=20, update epochs=2, learning rate=0.01. The TaskSet adapter handles conditional optimizer families; inactive dimensions are canonicalized before GP scoring. Old three-start presets are not used.

SemanticOPT uses five learned starts, then 95 decisions with two candidates and success-weighted expected improvement. It retains the ML configuration repair, exact-configuration prediction refresh, shared default forecast, failure probabilities and failure accounting.

Each method has 100 attempts per task, 1,000 inner training steps, one replica, a 2,400-second whole-evaluation deadline and minimizing min_normalized_valid_outer. Failed/timeout attempts count; infrastructure faults pause the affected task. An unknown started evaluation is never automatically repeated. Results record measured objectives only. The outer optimizer seed is 1; historical TaskSet inner training remains stochastic.

## Resources

- A800 GPU0 generates all 2,000 BOLT starts, then becomes a second SemanticOPT replica.
- A800 GPU3 serves SemanticOPT from launch. Full model plus LoRA loads verified all 256 tensors.
- 32 coordinators on LLMOptimizer2 and 33 on LLMOptimizer4, approximately evenly split with borrowing when one method has no claimable tasks.
- CPU evaluations use one thread each, nice +8 and a host-wide admission limit that adapts to measured cgroup CPU usage and memory. Coordinator count is not a claim of 65 continuously available CPU cores.
- Both hosts share durable task locks and result storage. Host4 reaches the local-only broker over an SSH tunnel.

## Verification

15 SemanticOPT/durability contract tests and five behavioral parity tests pass. The parity fixtures execute the frozen ML sampler/port and SemanticOPT decision methods. Numeric LOLBO proposals and fitted GP parameters match; TaskSet GP checkpoint restoration preserves the queued batch and subsequent refit. Exactly ten learned plus 90 BO attempts are checked even with failures/timeouts.

Real probes passed eleven BOLT evaluations (ten learned starts plus the first fitted-GP LOLBO proposal), six SemanticOPT evaluations (five starts plus two-candidate selection), a heavy TaskSet evaluation, and a host4 CPU evaluation. A full late-history conversation of 29,572 input tokens used 26.24 GiB peak reserved GPU memory. Durable broker replay was verified. The configured 65,536-token ceiling is a hard refusal threshold; the live memory probe covered 29,572 tokens.

Prelaunch probes caught and fixed missing writable optimizer directories and task-definition JSON files in the prepared private runtime. They also caught failure classification that incorrectly treated timeout metadata as an actual timeout. These failed probes are retained under evidence/*.failed_* and are separate from production results. All final launch gates passed after correction.

## Files

- protocol.json: frozen method settings and necessary domain adaptations.
- checksums.json: frozen source, assets, service configuration and settings.
- launch_gates.json and evidence/: final validation evidence.
- services/launch.json: actual host launch records and PIDs.
- services/handoff.json: global BOLT-to-SemanticOPT GPU handoff state.
- results/bolt/ and results/semanticopt/: independent SQLite task ledgers.
- starts/: raw BOLT responses, repair evidence, generation RNG and ten-start task completion. COMPLETE.json is written only after all 2,000 starts commit.

Run `python code/status_campaign.py` for a read-only progress snapshot. Paused tasks require inspection; do not clear them or rerun unknown evaluations automatically.
