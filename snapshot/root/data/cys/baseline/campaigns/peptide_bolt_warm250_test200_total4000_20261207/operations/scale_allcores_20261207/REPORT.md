# Four-host CPU expansion

BOLT uses all four connected hosts with 76 maximum concurrent workers, 182 optimization CPU cores and six support cores, covering the 188-core aggregate quota. All 200 tasks are assigned exactly once. The scientific recipe and per-task 250 saved warm +3750 new unique configuration budget are unchanged.

| Host | Workers | Optimization cores | Support cores |
|---|---:|---:|---:|
| LLMOptimizer4 | 32 | 64 | 0 |
| LLMOptimizer5 | 32 | 64 | 0 |
| Controller | 4 | 30 | 2 |
| LLMOptimizer3 | 8 | 24 | 4 |

Latest status: final_live_snapshot.json. All hosts reported running and zero current task failures; four inference endpoints were responsive with zero lifetime errors since restart. Direct thread affinity audits passed, including GPU3's eight workers. Allocation is not sustained utilization: CPU samples show idle periods caused by inference and shared-storage waits. GPU3 worker wait channels specifically indicate shared filesystem I/O. No whole-campaign ETA is established.

Preserved 40 prior task checkpoints containing 28,749 fresh evaluations before resumption. Fixed VAE cache eviction under concurrent requests; 16-task-bank regression passed without oracle calls. Scientific task.py and recipe hashes unchanged. Operational allocation/thread tests passed. See checkpoint_audit.json, deployment.json, service_capacity_check.json and LLMOptimizer3.thread_audit.json.
