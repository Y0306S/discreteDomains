# Resumed BOLT query continuation

The nine remaining tasks in `query_bolt30_lolbo_total800_20261123` were resumed
on 29 November 2026 with an explicitly authorized random valid proposal fallback.
The original recipe, frozen VAE, measured history and budget remain pinned:
30 BOLT warm-start observations plus 77 batches of 10, or 800 observations per task.

The amendment is implemented in the snapshot of
`query_bolt_focus_migration_20261127/random_feasible_fallback.py` and selected by
`random_feasible_fallback_20261129.json`. It applies to the nine unfinished tasks
only. It preserves journaled batches and retained valid latent proposals. Future
batches attempt LOLBO proposals first and fill missing slots with random plans
after the bounded decoder retries. Random plans pass strict native codec checks,
exclude cross joins, and are unique against prior observations and the batch.
They are encoded with the same VAE before subsequent surrogate updates.

`prepare_remaining_fallback.py` backs up and audits the journals, rejects
unresolved SQL calls and stages proposals without executing SQL.
`resume_remaining_fallback.py` verifies unchanged measurements and releases
only the audited pauses onto nine idle database slots. The original two-task
fallback amendment remains immutable because its hash is part of earlier results.
Per-task `random_feasible_provenance.json`, trajectory source fields and proposal
checkpoints identify the amended proposals; report the resumed experiment as
BOLT/LOLBO with a random feasible fallback.

`migration/publish_bolt_completion.py` checks the actual 200 completion files,
validates their budgets and records fallback counts before capturing fresh
campaign and operational archives. It uploads to the private
`shansoround/discrete-domains-results` dataset under
`completed-query-bolt-20261129`, verifies remote archive hashes and writes a
publication receipt. A partial earlier snapshot cannot satisfy this completion
gate. The existing frozen model bundles are published separately.

The installed job checks every 300 seconds, begins immediately and exits after
verified publication. Its state, process identity and log are stored in
`/root/data/discreteDomains-bolt-final-publication-20261129`. A `STOP` file in that
directory stops the publication job without stopping optimization. The detached
process provides background execution and file reports, not automatic chat messages.
