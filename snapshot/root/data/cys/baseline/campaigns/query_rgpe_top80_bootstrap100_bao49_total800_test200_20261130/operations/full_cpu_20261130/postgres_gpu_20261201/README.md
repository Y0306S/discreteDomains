# Spare GPU-host CPU capacity for query RGPE SQL evaluation

User redirected the proposed VAE32 expansion to PostgreSQL evaluation capacity on 1 December 2026. The eight staged VAE additions, dispatcher and new tunnels were stopped by owned PID/start-tick identity. The original24 author-VAE services and original CPU4/CPU5 pools stay active.

Four added evaluator slots48–51 use otherwise unassigned GPU-host CPU groups16–19,28–31,32–35,36–39. Each has three PostgreSQL CPUs and one optimizer CPU, ports20900–20903, an isolated verified database copy on shared storage,1GiB shared buffers,64MiB work_mem, two query parallel workers and RAM-backed SystemV DSM. Copies come from the clean shut-down reference database; every copied file is checksummed, pg_hint_plan is checked, and title/movie_info cardinalities are validated. Disk placement differs from RAM databases on CPU4/CPU5 and is recorded in specs and status; resource placement can affect measured query runtimes.

The GPU host has28CPU-seconds/s and112GiB memory quota; the existing24VAEs consumed approximately10CPU cores during the earlier sample. Added evaluators are provisioned sequentially with16GiB minimum free memory. Admission starts one evaluator, observes60seconds of live resources before each addition, then allows up to four only if at least16GiB headroom remains and aggregate CPU use is below24cores. Preserve headroom for VAE inference, OS and other work. This is a measured admission bound, not a claim that every visible logical core can execute simultaneously.

The original scientific recipe, Bao49 rows, fixed80sourceGPs, bootstrap100 weights, random-valid fallback amendment, frozen authorVAE and800total observations/query remain unchanged. Shared per-task leases prevent duplicate work. Each new worker uses a local PostgreSQL instance and directly calls the existing24localVAEs. No queued or completed SQL measurements are replayed.

Operational fleet status now includes LLMOptimizer3, up to52evaluators and208logicalCPU affinity slots across hosts, with156cores worth of combined quota shared with VAE inference onGPU3. The original48worker processes need no restart; the CPU4supervisor is replaced to aggregate the third host and adopts its existing workers.

Evidence: setup.log, slot*/copy_manifest.json and ready.json, ready.json/complete.json, admission.json and deployment_verified.json.
