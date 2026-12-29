Resource transfer after peptide FSBO completion

The user authorized packing two GPU workers on each of LLMOptimizer2 GPUs 1 and 2, plus one on GPU 0 and one on GPU 3.

GPU 0 retains one BOLT start generator. Its existing supervisor changes it to one SemanticOPT replica after all 2,000 starts are committed. GPU 3 retains one SemanticOPT replica. Four new SemanticOPT replicas run on GPUs 1 and 2, two per GPU, with a 32 GiB PyTorch allocation cap per replica. Existing peptide GPU services remain available for their queued workflows.

All four new replicas loaded the exact saved adapter (256 tensors verified) and concurrently generated from the longest saved production prompt: 29,572 input tokens, configured maximum output 2,048 tokens, actual output 240 tokens. All four returned identical text with the saved RNG state; each peaked at 26.803 GiB reserved memory and took about 45 seconds. This validates the recorded prompt, not every possible 65,536-token input. Production tasks and their ledgers were not used for these diagnostic generations.

The four replicas have joined the live broker, raising SemanticOPT from one to five replicas. Their membership is persisted in broker.json through the resource-gpu-packing-20261031 maintenance revision. The original experiment protocol and task identity remain unchanged. GPU 0 later raises SemanticOPT to six through the existing handoff.

CPU takeover now occurs incrementally as individual ORPO+FSBO workers finish successfully. Each new coordinator records a distinct finished source worker as its capacity credit. When a preferred CPU is still assigned to an active source worker, host4 takes a different finished worker's CPU. The handoff checks every ten seconds until the planned host limit is issued; it does not wait for the whole source pool. Seven targeted tests cover partial handoff, active CPU avoidance, stale records, failed-task evidence, worker limits and duplicate prevention.

All five additional host2 coordinators and eighteen additional host4 coordinators are now live: 37 plus 51, or 88 combined. Both source pools were still running when this handoff completed. Each new process passed checks for its command, CPU affinity, unique finished-source credit, absence of primary/source affinity overlap, started log and lack of traceback or pause. The temporary handoff supervisors exited after issuing their full allocation.

Additional workers call the frozen task runner and oracle. They use the existing separate admission pools that measure total host CPU and memory, retain nice +8 and thread limits, and adjust new admissions without interrupting evaluations. More coordinators can wait for GPU inference or admission; their count is not a promise of concurrent CPU evaluations. Host4 retains capacity for eleven peptide source GP workers and two reserve CPU-equivalents, and host2 targets three reserve CPU-equivalents. Actual host CPU use remains adaptive.

The model, split, 100-attempt budgets, evaluation timeout, objective, prompts and optimizer implementations were not changed. No training job or running evaluation was restarted for this transfer. The eleven earlier paused trajectories were separately recovered through the user-authorized, audited replacement measurements.

Current state: services/resource_allocation.json. GPU validation: evidence/gpu_packing_validation.json. CPU allocation checks: evidence/released_cpu_plan_validation.json. Future CPU launch records: services/released_cpu_handoff.LLMOptimizer2.json and services/released_cpu_handoff.LLMOptimizer4.json.

Incremental handoff evidence: evidence/incremental_cpu_handoff_20261031/; source and resource files before this change are backed up there.
