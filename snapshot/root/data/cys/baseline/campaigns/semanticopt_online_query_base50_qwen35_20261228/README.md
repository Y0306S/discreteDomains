# SemanticOpt query: first 50 tasks with base Qwen

This is a fresh first cohort, authorized on 28 December 2026. It uses the first
50 tasks in the registered 200-task order, with untouched Qwen3.5-9B weights and
no trained checkpoint or adapter. No training runs before these first 50 tasks.
The selected budget is 800 observations per task: the exact saved 50 random-plan
measurements from the FSBO comparison, followed by 750 new SQL evaluations in
75 batches of ten. Censored initialization measurements remain censored; their
original measurement-time limits and provenance are retained. New SQL uses a
50-second statement limit. Initialization observations are reused, not measured
again. There are 37,500 new SQL evaluations in this cohort.

The method follows the existing direct-space batch SemanticOpt implementation:
each batch sees the task, all 50 initialization measurements, recent feedback,
and the incumbent. It requests ten discrete plans before seeing their results.
Every candidate is validated without implicit codec repair and deduplicated
against history. Up to four LLM requests are made per batch; missing valid slots
are filled by the existing constrained random policy and explicitly labelled.
This batch variant does not use LOLBO, a VAE, or GP acquisition. Later online
fine-tuning and cohort promotion remain at a review boundary after these 50.

The GPU host has four A800s and three independent BF16 base-Qwen replicas per
GPU (12 total). The model is read in place; weight shards were hashed and their
size/mtime checked. Each process has a 25.5 GiB allocator ceiling and a 256 MiB
prompt cache. Inputs are capped at 15,360 tokens with an output cap of 16,384;
all 50 first-batch prompts fit without truncating initializations. Long retries
reuse their first batch prompt, preserving the existing cache policy. All model
requests and RNG state are journaled by the inference broker.

Twenty-four PostgreSQL clusters already exist across LLMOptimizer4 and
LLMOptimizer5. This run reuses seven on each host, ports 24800–24806. It creates
no database copies. Each lane retains four PostgreSQL CPUs and one coordinator
CPU (35 assigned logical CPUs per host, against 64-core quotas). The remaining
ten clusters are not admitted. Shared storage is nearly full and each CPU host
has about 28 GiB free tmpfs at admission; the existing 2 GiB temp-file limit,
host-local spill paths, and 12 GiB tmpfs admission reserve remain in place.
The temp limit applies to PostgreSQL processes, so it is not a hard aggregate
per-host spill reservation. Actual utilization varies during inference waits.

TaskSet continues independently on the GPU host. Inference is pinned to CPUs
64–75 and the broker to 76, outside TaskSet's 0–49 affinity range; they still
share the host's 40-core cgroup quota. No TaskSet worker is stopped or migrated.

Each task has an independent lease, SQLite measurement journal and saved RNG.
A task failure creates its own failure.json and does not stop the other tasks.
A completed oracle result is persisted as a measured pending item before its
final row commit. Ambiguous in-flight SQL is never automatically replayed.
Workers lease each database through the predecessor's .bolt_cpu_use.lock too.
Remote workers access the broker through loopback-only SSH reverse forwarding.

Inspect status.json, operations/LLMOptimizer{4,5}.status.json, and task
query/runs/TASK/status.json for progress. Run operations/runtime.py status to
refresh counts directly. Logs are in logs/TASK.log. A STOP file requests a drain
at evaluation boundaries; it does not kill an active statement. Do not clear a
task's failure marker or restart an in-flight SQL call without a journal audit.
Process ownership receipts are in processes/; validate PID plus start ticks on
the recorded host before any process action.

operations/finish.py uploads each completed task to the existing Hugging Face
results dataset, verifies remote file metadata, and publishes the reproducibility
bundle after 50/50. It releases only this campaign's GPU services when the cohort
finishes and writes READY_FOR_CUMULATIVE_TRAINING.json. It does not launch training
or admit the next cohort. Raw generation responses, rejected proposals, fallback
provenance, censoring, and every measured point are retained.
