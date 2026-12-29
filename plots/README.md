# Convergence plots: query, peptide, ML and TaskSet

The **exact historical plotting code** is preserved under
[`snapshot/root/reports`](../snapshot/root/reports). The machine-readable
[`catalog.json`](catalog.json) lists all 66 plotting scripts and report helpers,
their original paths, domain coverage and SHA256 hashes. This includes earlier
versions as well as the latest completed comparisons listed below. Dates and
cohorts remain explicit; these are not interchangeable experiments.

| Figure / comparison | Exact source in this repository | Measured cohort / budget |
| --- | --- | --- |
| Completed query BOLT/LOLBO vs ORPO + FSBO, runtime and paired rank | [build_report.py](../snapshot/root/reports/query_bolt_vs_our_completed800_20261130/build_report.py) | 200 queries; 800 total observations, including 30 shared warm starts |
| Query FSBO, LOLBO, TPE, SemanticOPT | [build_plot.py](../snapshot/root/reports/query_convergence_four_methods_20261117/build_plot.py) | 200 queries; historical Bao initialization; see script's budget audit |
| Peptide FSBO, LOLBO, TPE, SemanticOPT | [build_plot.py](../snapshot/root/reports/peptide_convergence_four_methods_20261117/build_plot.py) | 200 peptides; 100 shared starts; baseline caps 5,000, SemanticOPT 1,000 new proposals |
| Query / peptide shared colors and smooth proposal-axis figures | [render_query_peptide_standardized_20261117.py](../snapshot/root/reports/render_query_peptide_standardized_20261117.py) | Query 1,000 proposals; peptide 5,000; explicit SemanticOPT plateaus |
| Query seconds and peptide MIC in paper-style units | [build_plots.py](../snapshot/root/reports/query_peptide_paper_units_20261117/build_plots.py) | Same 200-task standardized arrays; query summed seconds, peptide mean predicted MIC |
| Peptide frozen / online / SemanticOPT, cap 4,000 | [plot_report.py](../snapshot/root/reports/peptide_cap4000_graphs_20261119/plot_report.py) | Selected 10 peptides; proposal and fresh-evaluation axes distinguished |
| Peptide rollback comparison | [plot_report.py](../snapshot/root/reports/peptide_rollback_completed9_20261120/plot_report.py) | The requested **nine completed** tasks at that snapshot; script asserts nine, not all ten |
| Final ML ORPO and ORPO + RL comparisons | [build.py](../snapshot/root/reports/ml_final_convergence_20261113/build.py) | 120 tasks; 80 attempts; observed-only 119-task companion |
| TaskSet, all ten included methods, convergence and average rank | [build_plot.py](../snapshot/root/reports/taskset_convergence_with_base_qwen_20261119/build_plot.py) | Same 200 tasks; 80 observed attempts including 3 warm starts |
| Shared ML / TaskSet presentation and rank helpers | [build_plots.py](../snapshot/root/reports/standardized_convergence_20261101/build_plots.py) | Historical common-budget comparisons; fixed cohort selection recorded in code |

The catalog also retains TaskSet RL/FSBO/BORA and ToSFiT variants, earlier ML
comparisons, query SemanticOPT plateau views and the other peptide comparisons.
ToSFiT's separate 20-task TaskSet comparison is not silently mixed into the
200-task ten-method figure. The newly running query RGPE campaign is not added
to these historical completed-result figures by this code publication.

## December online and completed-baseline additions

The [online protocol map](../docs/ONLINE_EXPERIMENTS.md) identifies newer method
versions and their separate budgets. Captured December report builders are listed
in `migration/inventory/online-sources.json`. Historical primary figures above
remain historical; this code update does not fabricate new full-cohort curves.
Use matched completed task subsets, label cohort boundaries and adaptation data,
preserve initialization/fresh/proposal axes and recompute ranks on the same tasks.
Report the measured LLM/random-fallback share beside SemanticOPT curves.

`audit_semanticopt_proposals.py` reads completed SQLite journals without inference
or SQL execution. Its dated [result](audits/semanticopt_base50_20261229.json)
separates duplicate/invalid/parse rejection events from evaluated proposal sources
and their observed outcomes. It is a partial-cohort diagnostic, not a controlled
source-quality comparison. The exact invocation is in the online protocol map.

## Reproduce on another machine

1. Follow [the migration guide](../docs/MIGRATION.md) to restore the original
   source layout. The scripts keep their original absolute `/root/...` paths
   and import dependencies; a Git clone by itself is not the measured data.
   Preview restoration with `python migration/restore_layout.py --destination
   /tmp/discreteDomains-preview`.
2. Restore measured histories, report caches, NPZ arrays, CSV tables and audits
   from the [Hugging Face result archives](../docs/RESULTS_PUBLICATION.md),
   using each archive's recorded source root. Include predecessor reports used
   by a builder, not just its final output folder. Model weights remain separate
   model artifacts. For paper-unit figures also restore the referenced paper
   `/root/21295_Scaling_Multi_Task_Bayes.pdf` (the script records its SHA256).
3. Use Python 3.11+ with NumPy, SciPy and Matplotlib. The exact environment
   exports are in [environments](../environments/README.md). Some raw-history
   readers also import experiment codecs/helpers from the restored source tree.
   Builders read histories and write figures/tables beside their script;
   reproduce in a restored analysis copy rather than overwriting the original
   report evidence.

Commands below assume that layout and measured inputs have been restored:

```bash
# Latest completed query comparison: seconds, rank, normalized views.
python3 /root/reports/query_bolt_vs_our_completed800_20261130/build_report.py

# Four-method source curves. Peptide extraction may reread baseline archives.
python3 /root/reports/query_convergence_four_methods_20261117/build_plot.py
python3 /root/reports/peptide_convergence_four_methods_20261117/build_plot.py

# Shared colors, 50-proposal checkpoints and explicit plateau assumptions.
python3 /root/reports/render_query_peptide_standardized_20261117.py \
  --domain both --peptide-cutoff 1000 --peptide-horizon 5000
python3 /root/reports/query_peptide_paper_units_20261117/build_plots.py

# ML; TaskSet (including stock Qwen and recomputed average ranks).
python3 /root/reports/ml_final_convergence_20261113/build.py
python3 /root/reports/taskset_convergence_with_base_qwen_20261119/build_plot.py

# Separate peptide adaptation / rollback comparisons.
python3 /root/reports/peptide_cap4000_graphs_20261119/plot_report.py
python3 /root/reports/peptide_rollback_completed9_20261120/plot_report.py
```

The TaskSet builder consumes the audited nine-method report
`taskset_convergence_rl_fsbo_bora_20261106`, which consumes
`taskset_convergence_rl_fsbo_20261106` and the original
`taskset_convergence_20261101` arrays. Restore these saved reports, or rebuild
their included scripts in that order after restoring their raw inputs. The ML
builder uses the `ml_convergence_main_methods_20261101` normalization/curves,
`ml_ckpt32_fsbo_convergence_20261105` curves and
`ml_orpo_convergence_20261110/compare.py` labels/colors. Input paths and hashes
are checked by the original builders and recorded in their audits.

## Metrics, smoothing and held values

- Colors and PCHIP interpolation come from the historical shared helpers;
  the latest two-method query comparison retains its own original palette.
  Publishing the code does not restyle earlier figures.
- Shared ML/TaskSet figures use shape-preserving PCHIP through observed means.
  Standardized query/peptide figures use PCHIP through 50-proposal checkpoints.
  The completed two-method query report additionally provides a causal trailing
  20-evaluation average. Raw curves/statistics remain unsmoothed. These are
  different documented display choices, not one universal smoothing rule.
- Query time is lower-is-better. Only uncensored measured runtimes improve its
  incumbent; timeout slots still count. Peptide uses best **feasible** predicted
  MIC (µmol/L, lower-is-better). Cached proposals and extra recentering calls
  have different accounting on proposal and fresh-evaluation axes.
- Historical four-method normalized query/peptide scores use retrospective
  pooled per-task bounds, dropping the slowest 20% for bounds only. ML retains
  its fixed historical normalization; TaskSet uses one minus its native
  normalized validation objective. They are not a common physical unit.
- In the standardized display, query SemanticOPT is deliberately held flat
  after proposal 200; peptide SemanticOPT uses its measured 1,000 proposals
  then is held flat through 5,000. Held values are not further measurements.
  The nine-task rollback report remains that historical nine-task snapshot.
- Average ranks are computed within each figure's displayed methods and matched
  tasks, with ties shared. The query latest report is a paired two-method rank;
  TaskSet recomputes ranks among all ten. Historical ML rank plots remain in
  the shared-helper reports. Changing the method set changes the rank.

Single-seed cohorts, random-valid fallback amendments, storage/host contention,
different execution dates, stopped tasks and unequal endpoints are disclosed
in the original builders and report audits. Inspect those before comparing
curves or wall times.

## Source verification

```bash
python3 migration/verify_snapshot.py
```

The plotting scripts are byte-identical to the source-server versions; they
were not rewritten for this publication. `migration/collect_plot_sources.py`
is the source-server collection tool, including transitive report helpers and
inventory updates. Generated figures and measured arrays stay in the separate
result archives rather than being duplicated into Git.

See [VALIDATION.md](VALIDATION.md) for the source-hash checks and numerical
reproduction performed for this publication.
