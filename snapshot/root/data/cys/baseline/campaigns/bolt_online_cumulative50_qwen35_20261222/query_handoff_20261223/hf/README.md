# Online BOLT Qwen3.5: cohort 2 query warm starts

50/50 query task pools validated. Each task has the original 30 shared plans plus
20 additional distinct valid connected plans, for 50 starts and 2,500 plans total.
Additional starts record model or random-valid provenance. The new policy caps
model attempts at 200, preserves pre-amendment histories, then fills distinct
random valid plans. Historical attempt counts remain explicit.

This is generation completion, not SQL scoring or BOLT optimization completion.
The additional 20 plans per task still require scoring before optimization.
The query round1 model is the verified five-epoch Qwen3.5-9B domain checkpoint;
its identity and weight hash are included. Model weights are not in this results export.

The archive preserves all query raw generation journals, source code, exact
shared30 records, validation and policy manifests, and the paused peptide partial
journals/completed pools. Every SQLite snapshot passed quick_check. Peptide
remains incomplete and paused for query-first CPU experiments.
