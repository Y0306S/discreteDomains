#!/usr/bin/env python3
"""Add the completed LLM+RGPE campaign to the audited eight-method comparison."""

import csv
from collections import Counter
from datetime import datetime
import importlib.util
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import rankdata


OUT = Path(__file__).resolve().parent
PREVIOUS = Path("/root/reports/ml_convergence_20261002_ckpt32_comparison")
METHOD = "ckpt32_rgpe"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def draw_ranks(base, curves, final_rows, timestamp):
    plt = base.plt
    fig = plt.figure(figsize=(12.8, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.39, wspace=0.2)
    panels = [(fig.add_subplot(grid[0, :]), "avg_rank", "All 132 tasks: equal weight per task"),
              (fig.add_subplot(grid[1, 0]), "avg_rank_cls", "Classification: 90 tasks"),
              (fig.add_subplot(grid[1, 1]), "avg_rank_rgs", "Regression: 42 tasks")]
    for axis, field, title in panels:
        for row in sorted(final_rows, key=lambda row: row["avg_rank"]):
            method = row["method"]
            axis.step(np.arange(1, 101), curves[method][field], where="post",
                      color=base.COLORS[method], linewidth=2.1,
                      linestyle="--" if method == METHOD else "-",
                      label=f"{base.LABELS[method]}: {row['avg_rank']:.3f}")
        axis.set(xlim=(1, 100), ylim=(len(final_rows) + 0.1, 0.9),
                 xlabel="Actual evaluation attempts", ylabel="Average rank (lower is better)", title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        axis.set_yticks(range(1, len(final_rows) + 1))
        axis.grid(axis="y", alpha=0.22)
    panels[0][0].legend(loc="upper left", ncol=3, frameon=False, fontsize=9,
                        title="Final average rank at evaluation 100", title_fontsize=9)
    fig.suptitle("ML test split: average rank across all 132 tasks", fontsize=17, y=0.975)
    fig.text(0.5, 0.932, "Seed 1 | Eight methods | Raw best-so-far scores | Ties share ranks",
             ha="center", fontsize=10, color="#555555")
    fig.text(0.5, 0.018, f"Timeouts consume attempts without improving the incumbent. Generated {timestamp}.",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.075, right=0.975)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"average_rank_convergence_seed1.{extension}", dpi=180)
    plt.close(fig)


def main():
    csv.field_size_limit(2**31 - 1)
    base = load_module("prior_comparison", PREVIOUS / "build_convergence.py")
    current = load_module("rgpe_evidence", OUT / "build_convergence.py")
    reference = load_module("benchmark_reference", base.REFERENCE)
    old_audit = json.loads((PREVIOUS / "audit.json").read_text())
    if base.file_digest(base.REFERENCE) != old_audit["reference_script_sha256"]:
        raise ValueError("The normalization/ranking reference changed")
    methods = old_audit["methods"] + [METHOD]
    if len(methods) != 8 or len(set(methods)) != 8:
        raise ValueError("Expected seven existing methods plus LLM+RGPE")
    root = current.CAMPAIGNS[METHOD]
    manifest = (root / "tasks_132.json").read_bytes()
    if base.digest(manifest) != old_audit["manifest_sha256"]:
        raise ValueError("The new campaign uses a different task split")
    tasks = json.loads(manifest)
    keys = sorted(base.task_key(task) for task in tasks)
    if len(keys) != 132 or len(set(keys)) != 132:
        raise ValueError("Expected the 132 unique fixed test tasks")
    cls = np.array([key.startswith("cls/") for key in keys])
    assert cls.sum() == 90 and (~cls).sum() == 42
    protocol_raw = (root / "protocol.json").read_bytes()
    protocol = json.loads(protocol_raw)
    if (protocol["manifest_sha256"] != base.digest(manifest)
            or base.file_digest(Path(protocol["adapter"]) / "adapter_model.safetensors") != protocol["adapter_sha256"]):
        raise ValueError("Current campaign manifest or adapter provenance mismatch")
    index_raw = (root / "task_index.json").read_bytes()
    index = json.loads(index_raw)
    records = [{**row, "method": METHOD} for row in index["tasks"]]
    if len(records) != 132 or {row["task_id"] for row in records} != set(keys):
        raise ValueError("New campaign is missing tasks or has duplicate task records")

    measured = np.full((8, 132, 100), np.nan)
    incumbent = np.full_like(measured, np.nan)
    statuses = np.full(measured.shape, "SUCCESS", dtype="U10")
    mi = {method: i for i, method in enumerate(methods)}
    ki = {key: i for i, key in enumerate(keys)}
    sources = []
    expected_old = {(method, key) for method in old_audit["methods"] for key in keys}
    if len(old_audit["sources"]) != len(expected_old):
        raise ValueError("Old audit source count mismatch")
    for source in old_audit["sources"]:
        identity = source["method"], source["task_id"]
        if identity not in expected_old:
            raise ValueError("Duplicate or unexpected old source")
        expected_old.remove(identity)
        perf, best, checksum, _ = base.read_trajectory(source)
        if checksum != source["trajectory_sha256"]:
            raise ValueError("Previously audited trajectory changed: " + source["trajectory"])
        measured[mi[identity[0]], ki[identity[1]]] = perf
        incumbent[mi[identity[0]], ki[identity[1]]] = best
        sources.append(source)
    if expected_old:
        raise ValueError("Missing old source")
    print("Revalidated hashes and scores for all 924 existing method/task runs", flush=True)

    for number, record in enumerate(records, 1):
        perf, best, checksum, rows = current.read_trajectory(record)
        verification = current.verify_ckpt32_rgpe_record(record, rows, protocol)
        position = mi[METHOD], ki[record["task_id"]]
        measured[position], incumbent[position] = perf, best
        statuses[position] = [row["evaluation_status"] for row in rows]
        sources.append({**record, "trajectory_sha256": checksum, "completion_validation": verification})
        if number % 12 == 0:
            print(f"Verified LLM+RGPE configurations and evaluation artifacts: {number}/132", flush=True)

    timeouts = statuses == "TIMEOUT"
    has_success = np.maximum.accumulate(np.isfinite(measured), axis=2)
    if (np.isnan(measured).any() or np.isposinf(measured).any()
            or not np.array_equal(np.isneginf(measured), timeouts)
            or not np.array_equal(incumbent, np.maximum.accumulate(measured, axis=2))
            or not np.array_equal(np.isneginf(incumbent), ~has_success)
            or not np.isfinite(incumbent[:, :, -1]).all()):
        raise ValueError("Missing results, invalid timeout encoding, or inconsistent incumbents")
    for m, k, trial in np.argwhere(timeouts):
        previous_best = incumbent[m, k, trial - 1] if trial else -np.inf
        if incumbent[m, k, trial] != previous_best:
            raise ValueError("A timeout changed the best successful result")
    if int(timeouts.sum()) != sum(record["failed"] for record in records):
        raise ValueError("Timeout counts disagree with completed task records")

    normalized = np.empty_like(measured)
    ranks = np.empty_like(measured)
    pools, scales = {}, []
    normalized_rows, rank_rows = [], []
    for k, key in enumerate(keys):
        values = measured[:, k, :].ravel()
        pool = sorted(values[np.isfinite(values)].tolist())
        pools[key] = pool
        dropped = math.floor(0.2 * len(pool))
        lo, hi = pool[dropped], pool[-1]
        if hi <= lo:
            raise ValueError("Degenerate normalization scale: " + key)
        scales.append({"task_id": key, "pool_size": len(pool), "n_dropped_for_scale": dropped,
                       "scale_min": lo, "scale_max": hi,
                       "excluded_timeouts": int(timeouts[:, k].sum())})
        for trial in range(100):
            scores = {method: float(incumbent[m, k, trial]) for m, method in enumerate(methods)}
            norms = reference.normalize_from_pooled_drop_worst(scores, pool, drop_worst_frac=0.2)
            ranked = reference.task_ranks(scores)
            for m, method in enumerate(methods):
                normalized[m, k, trial], ranks[m, k, trial] = norms[method], ranked[method]
                normalized_rows.append({"method": method, "task_id": key, "task_type": key.split("/")[0],
                                        "trial": trial + 1, "measured_perf": measured[m, k, trial],
                                        "best_so_far": scores[method], "normalized_best_so_far": norms[method],
                                        "evaluation_status": statuses[m, k, trial]})
                rank_rows.append({"method": method, "task_id": key, "task_type": key.split("/")[0],
                                  "trial": trial + 1, "best_so_far": scores[method], "task_rank": ranked[method]})
    if not np.isfinite(normalized).all() or (np.diff(normalized, axis=2) < -1e-12).any():
        raise ValueError("Invalid or decreasing normalized convergence")
    if not np.allclose(ranks.sum(axis=0), 36):
        raise ValueError("Ranks do not sum to the eight-method total")
    differences = np.diff(np.sort(incumbent, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    scipy_ranks = rankdata(-incumbent, method="average", axis=0)
    if not np.array_equal(ranks[:, separated], scipy_ranks[:, separated]):
        raise ValueError("Ranks disagree with the independent SciPy check")

    final_raw = {(key, method): float(incumbent[m, k, -1])
                 for m, method in enumerate(methods) for k, key in enumerate(keys)}
    ref_rows, _, ref_norm = reference.build_metric_rows(
        methods, final_raw, keys, {method: 132 for method in methods},
        pooled_trial_norm=True, trial_pools_by_task=pools, drop_worst_frac=0.2)
    ref_final = {row["variant"]: row for row in ref_rows}
    expected_norm = np.array([[ref_norm[key][method] for key in keys] for method in methods])
    if not np.allclose(normalized[:, :, -1], expected_norm, rtol=0, atol=1e-12):
        raise ValueError("Normalized endpoints disagree with the original benchmark")

    score_curves, rank_curves = {}, {}
    score_curve_rows, rank_curve_rows, final_rows = [], [], []
    for m, method in enumerate(methods):
        matrix = normalized[m]
        score_curves[method] = {"mean_norm": matrix.mean(axis=0), "mean_balanced_norm": matrix.mean(axis=0),
            "mean_cls_norm": matrix[cls].mean(axis=0), "mean_rgs_norm": matrix[~cls].mean(axis=0),
            "mean_type_balanced_norm": 0.5 * (matrix[cls].mean(axis=0) + matrix[~cls].mean(axis=0))}
        rank_curves[method] = {"avg_rank": ranks[m].mean(axis=0), "avg_rank_cls": ranks[m, cls].mean(axis=0),
            "avg_rank_rgs": ranks[m, ~cls].mean(axis=0),
            "avg_rank_balanced": 0.5 * (ranks[m, cls].mean(axis=0) + ranks[m, ~cls].mean(axis=0))}
        weighted = (90 * score_curves[method]["mean_cls_norm"] + 42 * score_curves[method]["mean_rgs_norm"]) / 132
        if not np.allclose(weighted, matrix.mean(axis=0), rtol=0, atol=1e-12):
            raise ValueError("Task-proportion weighting mismatch")
        for field in ("avg_rank", "avg_rank_cls", "avg_rank_rgs"):
            if not math.isclose(rank_curves[method][field][-1], ref_final[method][field], abs_tol=1e-12):
                raise ValueError("Final ranks disagree with the benchmark reference")
        for trial in range(100):
            score_curve_rows.append({"method": method, "trial": trial + 1, "classification_tasks": 90,
                                     "regression_tasks": 42,
                                     **{field: float(value[trial]) for field, value in score_curves[method].items()}})
            rank_curve_rows.append({"method": method, "trial": trial + 1, "tasks": 132,
                                    **{field: float(value[trial]) for field, value in rank_curves[method].items()}})
        final_rows.append({"rank": 0, "method": method, "tasks": 132,
                           **{field: float(value[-1]) for field, value in score_curves[method].items()},
                           **{field: float(value[-1]) for field, value in rank_curves[method].items()},
                           "classification_weight": 90 / 132, "regression_weight": 42 / 132,
                           "attempts": 13200, "successful_evaluations": int((~timeouts[m]).sum()),
                           "timeouts": int(timeouts[m].sum())})
    positions = reference.task_ranks({row["method"]: -row["avg_rank"] for row in final_rows})
    final_rows.sort(key=lambda row: (-row["mean_norm"], row["method"]))
    for rank, row in enumerate(final_rows, 1):
        row["rank"], row["avg_rank_position"] = rank, positions[row["method"]]
    model_rows = base.add_ml_model_scores(final_rows, methods, keys, final_raw, pools, 0.2, reference)

    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    base.LABELS[METHOD] = "ckpt32 (LLM+RGPE)"
    base.COLORS[METHOD] = "#009DB5"
    base.draw_plot(score_curves, [row["method"] for row in final_rows], {"cls": 90, "rgs": 42}, OUT, timestamp)
    draw_ranks(base, rank_curves, final_rows, timestamp)
    for filename, rows in (("convergence_by_trial.csv", score_curve_rows),
                           ("normalized_task_curves.csv", normalized_rows),
                           ("normalization_scales.csv", scales), ("final_scores.csv", final_rows),
                           ("final_scores_by_ml_model.csv", model_rows),
                           ("average_rank_by_trial.csv", rank_curve_rows),
                           ("average_rank_by_task.csv", rank_rows),
                           ("average_rank_final.csv", sorted(final_rows, key=lambda row: row["avg_rank"]))):
        base.write_csv(OUT / filename, rows)
    progress = [{field: row.get(field) for field in
                 ("method", "task_id", "status", "attempts", "successful", "failed", "host", "trajectory")}
                for row in sources]
    base.write_csv(OUT / "progress_tasks.csv", progress)
    affected = [{field: record[field] for field in ("task_id", "attempts", "successful", "failed")}
                for record in records if record["failed"]]
    save_json("audit.json", {
        "generated_at": timestamp, "methods": methods, "tasks": 132, "datasets": len({task["dataset"] for task in tasks}),
        "attempts": 100, "seed": 1, "task_types": {"cls": 90, "rgs": 42},
        "score_weighting": "task_proportion", "classification_weight": 90 / 132, "regression_weight": 42 / 132,
        "drop_worst_fraction": 0.2, "scale_pool_methods": methods,
        "normalization_pool": "Finite measured successful evaluations only; timeouts retain attempt slots",
        "reference_script": str(base.REFERENCE), "reference_script_sha256": base.file_digest(base.REFERENCE),
        "reference_table": str(base.REFERENCE_CSV), "reference_table_sha256": base.file_digest(base.REFERENCE_CSV),
        "manifest_sha256": base.digest(manifest), "prior_audit": str(PREVIOUS / "audit.json"),
        "prior_audit_sha256": base.file_digest(PREVIOUS / "audit.json"),
        "protocol_sha256": base.digest(protocol_raw), "task_index_sha256": base.digest(index_raw),
        "adapter_sha256": protocol["adapter_sha256"],
        "new_campaign": {"complete_budgets": 132, "clean_tasks": 129, "successful_evaluations": 13087,
                         "timeouts": 113, "affected_tasks": affected},
        "verification": {"old_trajectory_hashes_rechecked": 924, "new_evaluation_artifacts_verified": 13200,
                         "new_adapter_loads_verified": 132, "per_task_normalized_endpoints_match_reference": True,
                         "average_rank_endpoints_match_reference": True,
                         "independent_scipy_task_trials": int(separated.sum()),
                         "attempts_before_first_success": int((~has_success).sum()),
                         "timeout_incumbents_unchanged": True, "ml_model_groups_match_overall": True},
        "sources": sources,
        "builder_files_sha256": {str(path): base.file_digest(path) for path in
                                 (Path(__file__), OUT / "build_convergence.py", PREVIOUS / "build_convergence.py")},
        "limitations": ["Mixed historical evaluation timeouts", "One seed per task",
                        "Historical ckpt32 GRPO lineage caveat remains; this is not the newly training ORPO model"],
    })
    (OUT / "task_index_ckpt32_rgpe.json").write_bytes(index_raw)
    table = "\n".join(f"| {base.LABELS[row['method']]} | {row['mean_norm']:.6f} | {row['avg_rank']:.6f} |"
                      for row in final_rows)
    failures = "\n".join(f"| {row['task_id']} | {row['successful']} | {row['failed']} |" for row in affected)
    (OUT / "README.md").write_text(f"""# ML Convergence With ckpt32 LLM+RGPE

Updated {timestamp}. All eight methods cover the same 132 fixed test tasks
(77 datasets, 90 classification tasks and 42 regression tasks), seed 1, with
100 evaluation attempts per task. The existing seven methods and the previous
report are preserved; the new campaign is added as an eighth curve.

## Completion

The LLM+RGPE campaign completed all 132 budgets: 13,087 successful evaluations
and 113 timeouts. 129 tasks have 100 successes; three contain timeouts:

| Task | Successful | Timeouts |
| --- | ---: | ---: |
{failures}

Timeouts consume one attempt and preserve the best successful result. They are
not fabricated scores and are excluded from the pooled normalization scale.
The first attempt on `cls/dionis/random_forest` timed out before any successful
observation. That slot has normalized score zero and worst rank; its first
successful incumbent becomes available at attempt 2. No future result is used
to fill an earlier attempt. All other tasks have a successful first attempt.

## Calculation

For each task, pool finite measured scores from all eight methods, drop the
lowest floor(20% of pool size) to set the lower bound, and use the maximum as
the upper bound. The plotted score is the clipped min-max normalized best
successful observation at each attempt. This calls the original benchmark's
`normalize_from_pooled_drop_worst` directly. Adding a method recalculates the
shared scale and therefore can change the other methods' normalized scores.

The primary mean gives each task equal weight: 90/132 classification and
42/132 regression. `mean_balanced_norm` retains its established column name
but uses these task proportions. `mean_type_balanced_norm` stores the optional
legacy 50/50 aggregate. Classification is balanced accuracy; regression is
negative MSE. No tasks or timeout attempts are dropped from the curves.

Average ranks use raw best-so-far scores and the benchmark's `task_ranks` with
its 1e-12 tie tolerance. They do not use normalized/clipped scores.

## Final Results

| Method | Mean Normalized Score | Average Rank |
| --- | ---: | ---: |
{table}

The main plot is `convergence_pooled_drop20pct_seed1.png` (also PDF).
`average_rank_convergence_seed1.png` (also PDF) shows ranks throughout the run.
`final_scores.csv` includes the overall results and per-ML-algorithm columns;
`final_scores_by_ml_model.csv` contains the 56 optimizer/algorithm summaries.
Detailed curves, scale bounds, task ranks, progress and provenance are also saved.

## Verification and Limits

All 924 previously audited trajectories matched their saved hashes. All 132
new tasks were checked against scheduler/session identities, saved checkpoint
configurations, and all 13,200 evaluation artifacts. Every task has evidence
of loading 496/496 tensors from the intended v4 ckpt32 adapter. All timeout
artifacts match the 2,400-second policy. Normalized endpoints and average ranks
match the benchmark functions, with independent SciPy checks for non-near-ties.

Older methods used different evaluation limits, so this is an attempt-budget
comparison, not equal wall-clock compute. The historical ckpt32 GRPO parent
inheritance concern remains. These results use the historical v4 model, not
the ORPO model whose retraining started today. There is one seed per task.

Reproduce with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH={root / 'code'} taskset -c 22 /root/blockdata/miniconda3/envs/openbox_qwen_eval/bin/python {Path(__file__)}
```
""")
    print(json.dumps({"output": str(OUT), "timeouts": int(timeouts.sum()), "final_scores": [
        {field: row[field] for field in ("rank", "method", "mean_norm", "avg_rank")}
        for row in final_rows]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
