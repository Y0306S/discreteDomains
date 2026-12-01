# Plot-source publication validation — 1 December 2026

- All 66 cataloged scripts/helpers match their source-server SHA256 hashes.
  Python sources parse successfully; literal existing report/experiment Python
  dependencies are present in the snapshot.
- `python3 migration/verify_snapshot.py` passed: 32,780 source hashes, ten
  required experiment entry points and 14 Python environment exports.
- The latest completed-query builder was run against the saved 200-query
  histories with a temporary output directory. Its per-task arrays and
  `convergence.csv` are identical to the original completed report.
- The final ML builder was run against the saved 120-task inputs with a
  temporary output directory. Normalized curves, raw incumbents, observation
  masks and `convergence_by_attempt.csv` are identical to the original report.
- The ten-method TaskSet builder revalidated all 200 stock-Qwen histories and
  generated temporary figures. Scores, per-task ranks and
  `convergence_and_rank.csv` are identical to the original report.
- The original peptide four-method `draw()` function generated PNG/PDF/SVG
  from its saved measured NPZ arrays, with finite monotone incumbents checked.
  The full peptide raw-history archive extraction was not repeated.
- `git diff --cached --check` passed. Experiment journals and original report
  outputs were not changed. Figures can differ in rendering metadata across
  environments; numerical reproduction was checked independently of file bytes.

This validates publication of the existing analyses. It is not a new optimizer
evaluation or a claim that historical cohorts, budgets or timing conditions
are identical across reports.
