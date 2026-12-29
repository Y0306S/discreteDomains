The two tasks remain resumed from their durable saved state. No fresh full run has replaced their existing trajectories.

Production records every fixed initial plan as itemNN.json, every fresh SQL evaluation as eventE.itemI.pkl, and every completed batch including cached proposals as eventE.scored.pkl. These source records continue as the workers run. The exporter is a read-only snapshot of these records; run export_points.py again for later CSV/JSONL snapshots. latest.json points to the latest export.

points.csv and points.jsonl identify each logical budget position, plan, raw score, runtime or penalty, censoring, cache status, and best exact incumbent. attempts.jsonl retains the two interrupted unknown attempts separately from their explicit second measurements. Unknown original runtimes are null. Censored resource penalties are not exact runtime observations. Each manifest contains source and output hashes and verifies a continuous committed prefix.

The normalized score reference and formula are pending clarification. Earlier query reports used clip((h-best_uncensored_runtime)/(h-l),0,1) with fixed task-specific bounds from pooled uncensored results, dropping the slowest floor(20%) only to select h. The prior bounds file and its hash are preserved as a candidate reference in each manifest. No normalized score has been fabricated or computed from a changing live range.
