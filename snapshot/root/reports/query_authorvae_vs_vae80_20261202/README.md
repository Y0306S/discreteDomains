# Author-VAE BOLT versus VAE80: provisional comparison

This fixed snapshot uses the ten author-VAE queries completed at the updated 2 December snapshot. Both checkpoints have exactly800observations per included query:30identical saved warm observations and770new evaluations. The other10queries are excluded from the main completed-cohort curves. Completion-based cohort selection can bias partial results; wait for all20for the final checkpoint comparison.

At the endpoint, summed best query execution time is20.528502seconds for the author VAE and18.424625seconds for VAE80,11.4188%higher with the author VAE. This sum measures the best SQL plan found for each query, not experiment walltime. Author wins2queries,VAE80wins7,and1ties. Paired mean ranks are1.7500and1.2500, respectively; lower is better. The earlier nine-query report is preserved in pre_recovery_9_completed/.

convergence.png/pdf/svg shows exact measured best-so-far curves in seconds and average rank. convergence_smoothed uses the same causal trailing20-observation average for both methods; reported endpoint metrics always come from unsmoothed values. The horizontal axis excludes the30shared warm observations. per_query_matched_budget shows all20queries at each query's own committed budget, explicitly labeling partial and unstarted rows. Those varying-budget rows must not be pooled as an800-observation result. No missing trajectory is extrapolated or held flat.

VAE80 is a saved historical control, not a simultaneous rerun. Hardware placement, contention, execution date, original GP RNG behavior and random fallback history differ. The observed difference cannot be attributed exclusively to VAE training.

Reproduce this exact snapshot with:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 plot_comparison.py

snapshot.json fixes the task cohort and curves, with SHA256 of each historical source record and both checkpoint identities. plot_comparison.py validates identical warm observations and reference file hashes when creating a new snapshot. Delete or rename snapshot.json only when intentionally creating a new timestamped report. CSV files contain unmodified metrics; summary.json records endpoints and caveats.
