# Additional query warm starts (generation only)

User authorized six trained warm-start model instances, three per A800 GPU. This stage generates20 additional unique connected valid join plans for each of200 held-out queries. Original30 are excluded. No SQL evaluation, random replacement or plan repair occurs.

The original warm SFT checkpoint, prompts, no-thinking S1B template and sampling are reused. Seeds are deterministic under this new campaign namespace. Config, source fingerprints, model weight reference, every request/response, rejection reason and accepted plan are durable here. Final aggregate: additional20_validated_pool.json. All new rows have evaluated:false and have no score. Existing BOLT evaluation queue remains held.

Progress: status.json; supervisor_status.json; runs/TASK/status.json. Raw inference: logs/replicaN.log. One finite supervisor owns generation and the six model instances; retries are bounded. After full final validation it stops only these six instances and writes READY_FOR_CPU_SWITCH.json. Do not switch hardware before that marker or an explicit safe pause.

To pause generation at response boundaries: create PAUSE in this directory. Saved results can be resumed with generate.py, or supervise.py after stopping its existing owned supervisor. Process ownership is recorded with PID/start_ticks; never signal unrelated processes or blindly clear locks. Coordinator uses bolt_clean_venv; inference services use taskset_qwen35_fast_20261030. External PG and VAE services are untouched.

Budget for later evaluation remains50 warm+750 BOLT=800 per task. The old BOLT runner/recipe still require a separate warm50 amendment before release. This generation stage does not implement or start those evaluations.

## User amendment:40attempt cap and random completion

LLM sampling is capped at40total attempts per query for its20additional plans. Preserve all valid pre-amendment results and historical attempts, including previous calls beyond40; make no further calls for those queries. Fill every remaining slot with seeded random connected native query plans, validated with the same strict plan, uniqueness and no-crossjoin checks. Additional plans are labeled trained_warm_start_model or random_valid_fallback, and all remain evaluated:false. No score is assigned or SQL executed. Policy and pre-change metadata are under amendments/cap40_randomfill_20261202.
