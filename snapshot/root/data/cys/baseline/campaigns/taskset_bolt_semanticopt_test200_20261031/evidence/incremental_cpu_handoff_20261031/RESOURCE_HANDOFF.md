Resource transfer after peptide FSBO completion

The user authorized packing two GPU workers on each of LLMOptimizer2 GPUs 1 and 2, plus one on GPU 0 and one on GPU 3.

GPU 0 retains one BOLT start generator. Its existing supervisor changes it to one SemanticOPT replica after all 2,000 starts are committed. GPU 3 retains one SemanticOPT replica. Four new SemanticOPT replicas run on GPUs 1 and 2, two per GPU, with a 32 GiB PyTorch allocation cap per replica. Existing peptide GPU services remain available for their queued workflows.

All four new replicas loaded the exact saved adapter (256 tensors verified) and concurrently generated from the longest saved production prompt: 29,572 input tokens, configured maximum output 2,048 tokens, actual output 240 tokens. All four returned identical text with the saved RNG state; each peaked at 26.803 GiB reserved memory and took about 45 seconds. This validates the recorded prompt, not every possible 65,536-token input. Production tasks and their ledgers were not used for these diagnostic generations.

The four replicas have joined the live broker, raising SemanticOPT from one to five replicas. Their membership is persisted in broker.json through the resource-gpu-packing-20261031 maintenance revision. The original experiment protocol and task identity remain unchanged. GPU 0 later raises SemanticOPT to six through the existing handoff.

The existing 32 local plus 33 host4 BOLT/SemanticOPT coordinators already use released CPU capacity through quota-aware admission. One-shot host-local handoff supervisors are now armed. When the corresponding ORPO+FSBO pool reports finished and has no failed task markers, they launch five additional coordinators on host2 and eighteen on host4. Total coordinator counts become 37 and 51 (88 combined), with approximately equal BOLT/SemanticOPT preferences and borrowing. Additional workers call the frozen run_task implementation and original oracle. They use separate, small admission pools that measure total host CPU and memory usage; they never interrupt evaluations. Their assigned CPU affinities are disjoint from the primary BOLT/SemanticOPT workers. Host4 leaves room for the eleven peptide source GP workers and two reserve cores; host2 keeps three reserve cores. Actual evaluation concurrency remains adaptive.

The model, split, 100-attempt budgets, evaluation timeout, objective, prompts and optimizer implementations were not changed. Paused trajectories remain paused. No training job or running evaluation was restarted for this transfer.

Current state: services/resource_allocation.json. GPU validation: evidence/gpu_packing_validation.json. CPU allocation checks: evidence/released_cpu_plan_validation.json. Future CPU launch records: services/released_cpu_handoff.LLMOptimizer2.json and services/released_cpu_handoff.LLMOptimizer4.json.
