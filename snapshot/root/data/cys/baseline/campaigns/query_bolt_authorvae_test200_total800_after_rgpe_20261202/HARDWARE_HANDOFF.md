# Controller hardware handoff

Saved 2026-12-02T15:45:56.069377+08:00.

The controller is at a safe hardware-switch boundary. No local experiment or warm-start LLM is running. BOLT200 is deliberately held by HOLD_FOR_WARM50 and both queue supervisors are stopped. Keep the hold through the hardware conversion and warm50 implementation. Remote RGPE and VAE services continue independently; do not shut down LLMOptimizer3/4/5.

Verified capacity: 80 database/worker lanes (40 each on CPU4/CPU5), including 32 verified extra databases. All 48 author-VAE endpoints are healthy from both CPU hosts, and the 24 added endpoints matched the original author service on encode and seeded decode. These are capacity numbers, not active BOLT workers or measured speedups. Admission starts conservatively and scales only with CPU, memory and IO headroom.

RGPE snapshot: 191/200 complete, 147871/150200 fresh evaluations. Recovery controllers report 9 live workers. Original RGPE live_workers omits recovered workers; use query_bolt_authorvae_test20_total800_20261201/operations/resume_20261202/status.json. Old author20 remains deliberately stopped and must not be resumed.

Next sequence:
1. User switches THIS controller to A800 GPU hardware, retaining the /root/data shared mount. Recheck GPU visibility, VRAM, memory and model hashes after reconnection.
2. Use the exact trained warm-start model to generate 20 additional valid unique plans for each of the 200 queries (4,000 accepted plans). Exclude each task's original 30 and generated duplicates. Preserve requests, responses, seeds, model identity and validation records on shared storage. Do not silently replace these warm-model recommendations with random plans.
3. Verify all 200 tasks have 20 accepted new plans and durable artifacts before advising the user to switch the controller to 64 CPU cores.
4. Amend and test the BOLT runner, recipe, pool validation, reporting and pins for 50 warm observations +750 BOLT evaluations (75 batches of 10), total800. Evaluate the20 extra warm plans before each task's BOLT stage. Generation itself needs no SQL. The current scientific runner/recipe STILL use the old30+770 protocol and must not be launched unchanged.
5. After ALL200 RGPE completions are valid, warm50 amendment and pool validation pass, release the deliberate hold and restart finite queue supervisors. Keep author checkpoint and scientific settings pinned.

Warm model: /root/data/cys/baseline/campaigns/query_warmstart_full800_20261112/model/checkpoint-1224 (full SFT Qwen3.5-9B, 18 shards, 18819627488 bytes; no adapter).
Identity/prompt source: query_our_fsbo_test200_20261116/recipe.json and batch_code/query_data.py build_prompt(task, [], sft=True). Match existing warm sampling from batch_recipe.json: temperature0.9, top_p0.9, top_k50, max_new_tokens1024, enable_thinking=False. Existing backends.py, qwen_inference_server.py and hf_qwen_client.py provide the validated backend/template.
Author VAE checkpoint: /root/data/cys/logs/query_train800_author_fixed_20261004/native/vae/CEB_64_author.ckpt; SHA25683a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1.

Campaign: /root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202
Expansion and receipts: /root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202/operations/scale80_20261202
Aggregate evidence: /root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202/operations/scale80_20261202/deployment_verified.json
New service supervisors are remote and own only added VAE services/forwards. Existing RGPE services remain unchanged. No SQL should be moved onto GPU3 because of prior corrupted short reads. No unknown interrupted SQL may be blindly replayed.

Tests before handoff: 12 campaign-queue tests passed, including RGPE dependency, admission guards and hold enforcement. New database receipts verify live postmasters and settings; added VAE inference smoke used zero SQL.
