#!/usr/bin/env python3
"""Plot complete ML campaigns using the existing pooled drop-20% score."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path("/root/data/cys/llmoptimizer_benchmark/benchmark_data")
REPO = Path("/root/blockdata/llmoptimizer_benchmark")
CAMPAIGNS = {
    "original": BASE / "ml_test_20_fixed_48h_20260925",
    "transfer": BASE / "ml_test_20_fixed_fsbo_rgpe_20260928",
}
REFERENCE = REPO / "examples/benchmark/plot_mltest20_algo40_avg_rank.py"
REFERENCE_CSV = REPO / (
    "benchmark_data/real_hpo_v2_mltest20_algo40/analysis/avg_rank/"
    "mean_norm_table_pooled_drop20pct_seed1.csv"
)
CKPT32_AUDIT = Path('/root/reports/ckpt32_deep_audit_20260929/audit.json')
LABELS = {"tpe": "TPE", "lolbo": "LOLBO", "random_search": "Random search",
          "ckpt32": "ckpt32", "fsbo": "FSBO", "rgpe": "RGPE"}
COLORS = {"tpe": "#1967A3", "lolbo": "#008A70", "random_search": "#C04459",
          "ckpt32": "#784CB0", "fsbo": "#B56D00", "rgpe": "#424242"}
TRIALS = 100


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def task_key(task):
    return "/".join(task[k] for k in ("task_type", "dataset", "algorithm"))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_trajectory(record):
    if (record["status"] not in ("complete", "reused_clean")
            or record["attempts"] != TRIALS or record["successful"] != TRIALS
            or record["failed"] != 0 or record.get("seed", 1) != 1):
        raise ValueError("Not a clean, complete seed-1 run: " + str(record))
    path = Path(record["trajectory"])
    raw = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    if len(rows) != TRIALS or [int(r["iter_idx"]) for r in rows] != list(range(TRIALS)):
        raise ValueError("Expected exactly one ordered row per attempt: " + str(path))
    algorithm = record["task_id"].split("/")[-1]
    if any(r["algorithm"] != algorithm for r in rows):
        raise ValueError("Wrong algorithm: " + str(path))
    if record["method"] in ("fsbo", "rgpe"):
        if any(int(r["trial_state"]) != 0 for r in rows):
            raise ValueError("Transfer trajectory contains a failed evaluation: " + str(path))
        for row in rows:
            config = json.loads(row["config_json"])
            if config.get("algorithm") != algorithm:
                raise ValueError("Saved configuration has the wrong algorithm: " + str(path))
    perf = np.asarray([float(r["perf"]) for r in rows])
    if not np.isfinite(perf).all():
        raise ValueError("Nonfinite result: " + str(path))
    best = np.maximum.accumulate(perf)
    if not np.allclose(best, [float(r["best_so_far"]) for r in rows], rtol=1e-12, atol=1e-12):
        raise ValueError("Saved best_so_far disagrees with measured results: " + str(path))
    return perf, best, digest(raw)


def verify_transfer_record(record):
    method, key = record["method"], record["task_id"]
    root = CAMPAIGNS["transfer"]
    state_path = root / "state" / method / (key + ".json")
    progress_path = root / "sessions" / method / key / "progress.json"
    state_raw, progress_raw = state_path.read_bytes(), progress_path.read_bytes()
    state, progress = json.loads(state_raw), json.loads(progress_raw)
    identity = record.get("identity")
    if (not identity or identity != state.get("run_identity")
            or identity != progress.get("identity")
            or state.get("method") != method or task_key(state) != key
            or state.get("status") != "complete" or state.get("returncode") not in (0, None)
            or progress.get("status") != "complete" or not progress.get("clean_complete")
            or progress.get("pending") is not False
            or progress.get("attempts") != TRIALS or progress.get("successful") != TRIALS
            or progress.get("failed") != 0 or progress.get("trajectory") != record["trajectory"]):
        raise ValueError("Transfer completion identity mismatch: " + key)
    command = state["command"]
    expected = {"--optimizer": method, "--seed": "1", "--task-type": state["task_type"],
                "--dataset": state["dataset"], "--algorithm": state["algorithm"]}
    for flag, value in expected.items():
        if command.count(flag) != 1 or command[command.index(flag) + 1] != value:
            raise ValueError("Transfer launch identity mismatch: " + key + " " + flag)
    return {"identity": identity, "state_sha256": digest(state_raw),
            "progress_sha256": digest(progress_raw)}


def progress_snapshot(indexes, tasks):
    rows = []
    for name, index in indexes.items():
        for record in index["tasks"]:
            row = {"method": record["method"], "task_id": record["task_id"],
                   "status": record["status"], "successful": record["successful"],
                   "failed": record["failed"], "attempts": record["attempts"],
                   "host": record.get("host"), "pending_evaluation_hours": "",
                   "evaluation_heartbeat_age_seconds": ""}
            if row["status"] == "running":
                session = CAMPAIGNS[name] / "sessions" / row["method"] / row["task_id"]
                pending = session / "evaluations" / str(row["attempts"]) / "execution.json"
                if pending.exists():
                    execution = json.loads(pending.read_text())
                    if execution.get("status") == "running":
                        row["pending_evaluation_hours"] = execution.get("elapsed_seconds", 0) / 3600
                        row["evaluation_heartbeat_age_seconds"] = datetime.now().timestamp() - execution["updated_at"]
            rows.append(row)
    expected = {task_key(task) for task in tasks}
    summary = {}
    for method in LABELS:
        selected = [row for row in rows if row["method"] == method]
        if {row["task_id"] for row in selected} != expected or len(selected) != len(tasks):
            raise ValueError("Progress manifest mismatch: " + method)
        counts = Counter(row["status"] for row in selected)
        summary[method] = {
            "complete": counts["complete"] + counts["reused_clean"],
            "running": counts["running"], "pending": counts["pending"],
            "other_statuses": {key: value for key, value in counts.items()
                               if key not in ("complete", "reused_clean", "running", "pending")},
            "successful_evaluations": sum(row["successful"] for row in selected),
            "failed_evaluations": sum(row["failed"] for row in selected),
        }
    return rows, summary


def draw_plot(curves, methods, counts, out, timestamp):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#303030", "text.color": "#202020",
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.8, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.39, wspace=0.2)
    panels = [(fig.add_subplot(grid[0, :]), "mean_balanced_norm", "Balanced score: 50% classification + 50% regression"),
              (fig.add_subplot(grid[1, 0]), "mean_cls_norm", f"Classification: {counts['cls']} tasks"),
              (fig.add_subplot(grid[1, 1]), "mean_rgs_norm", f"Regression: {counts['rgs']} tasks")]
    x = np.arange(1, TRIALS + 1)
    for axis, key, title in panels:
        for method in methods:
            axis.step(x, curves[method][key], where="post", label=LABELS[method],
                      color=COLORS[method], linewidth=2.2)
        axis.set(xlim=(1, TRIALS), ylim=(0, 1.02), xlabel="Actual evaluation attempts",
                 ylabel="Normalized best-so-far score", title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        axis.grid(axis="y", alpha=0.22)
    panels[0][0].legend(loc="lower right", ncol=len(methods), frameon=False)
    fig.suptitle("ML test split: convergence across all 132 tasks", fontsize=17, y=0.975)
    fig.text(0.5, 0.932, "Seed 1 | Pooled min-max scale after dropping worst 20% | Higher is better",
             ha="center", fontsize=10, color="#555555")
    fig.text(0.5, 0.018,
             f"Fixed task scales from all 100 evaluations of the plotted methods.  Generated {timestamp}.",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(top=0.86, bottom=0.09, left=0.075, right=0.975)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"convergence_pooled_drop20pct_seed1.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["ckpt32", "tpe", "lolbo", "random_search", "rgpe"], choices=list(LABELS))
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    methods = args.methods
    if len(methods) < 2 or len(set(methods)) != len(methods):
        parser.error("Choose at least two distinct methods")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(2**31 - 1)
    spec = importlib.util.spec_from_file_location("reference_norm", REFERENCE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    if reference.PRIMARY_DROP_FRAC != 0.20:
        raise ValueError("Reference no longer uses drop-20%")

    indexes, index_bytes = {}, {}
    for name, root in CAMPAIGNS.items():
        index_bytes[name] = (root / "task_index.json").read_bytes()
        indexes[name] = json.loads(index_bytes[name])
    manifest = (CAMPAIGNS["original"] / "tasks_132.json").read_bytes()
    if manifest != (CAMPAIGNS["transfer"] / "tasks_132.json").read_bytes():
        raise ValueError("Campaign task manifests differ")
    tasks = json.loads(manifest)
    keys = [task_key(task) for task in tasks]
    if len(tasks) != 132 or len(set(keys)) != 132:
        raise ValueError("Expected 132 unique dataset-algorithm tasks")
    counts = Counter(task["task_type"] for task in tasks)
    all_records = [record for index in indexes.values() for record in index["tasks"]]
    records = {}
    for method in methods:
        selected = [record for record in all_records if record["method"] == method]
        if len(selected) != len(tasks) or {record["task_id"] for record in selected} != set(keys):
            raise ValueError("Incomplete or duplicate task coverage: " + method)
        records[method] = {record["task_id"]: record for record in selected}

    verified_ckpt32 = {}
    if "ckpt32" in methods:
        deep_audit = json.loads(CKPT32_AUDIT.read_text())
        if not deep_audit["passed"] or deep_audit["errors"]:
            raise ValueError("ckpt32 must pass its detailed audit before inclusion")
        verified_ckpt32 = {record["task_id"]: record for record in deep_audit["tasks"]}
        if set(verified_ckpt32) != set(keys):
            raise ValueError("ckpt32 audit does not cover this task manifest")

    normalized = {method: [] for method in methods}
    pools, final_scores, sources, scales, task_rows = {}, {}, [], [], []
    for task, key in zip(tasks, keys):
        perfs, bests = {}, {}
        for method in methods:
            record = records[method][key]
            completion_validation = verify_transfer_record(record) if method in ("fsbo", "rgpe") else None
            perfs[method], bests[method], checksum = read_trajectory(record)
            if method == "ckpt32":
                approved = verified_ckpt32[key]
                if (approved["trajectory_sha256"] != checksum or approved["identity"] != record["run_id"]
                        or approved["trajectory"] != record["trajectory"]):
                    raise ValueError("ckpt32 trajectory differs from its audited result: " + key)
            sources.append({**record, "trajectory_sha256": checksum,
                            "completion_validation": completion_validation})
            final_scores[key, method] = float(bests[method][-1])
        pool = sorted(float(value) for method in methods for value in perfs[method])
        pools[key] = pool
        dropped = math.floor(reference.PRIMARY_DROP_FRAC * len(pool))
        lo, hi = pool[dropped], pool[-1]
        if hi <= lo:
            raise ValueError("Degenerate pooled scale needs explicit treatment: " + key)
        scales.append({"task_id": key, "metric": task["metric"], "pool_size": len(pool),
                       "n_dropped_for_scale": dropped, "scale_min": lo, "scale_max": hi})
        curves = {method: [] for method in methods}
        for trial in range(TRIALS):
            # Use the leaderboard's exact function with one fixed pool per task.
            scores = {method: float(bests[method][trial]) for method in methods}
            norms = reference.normalize_from_pooled_drop_worst(scores, pool, drop_worst_frac=0.20)
            for method in methods:
                curves[method].append(norms[method])
                task_rows.append({"method": method, "task_id": key, "task_type": task["task_type"],
                                  "trial": trial + 1, "measured_perf": float(perfs[method][trial]),
                                  "best_so_far": scores[method], "normalized_best_so_far": norms[method]})
        for method in methods:
            normalized[method].append(curves[method])

    cls_mask = np.asarray([task["task_type"] == "cls" for task in tasks])
    curves, aggregate_rows = {}, []
    for method in methods:
        matrix = np.asarray(normalized[method])
        if not np.isfinite(matrix).all() or (np.diff(matrix, axis=1) < -1e-12).any():
            raise ValueError("Invalid or decreasing convergence curve: " + method)
        cls_mean, rgs_mean = matrix[cls_mask].mean(axis=0), matrix[~cls_mask].mean(axis=0)
        curves[method] = {"mean_cls_norm": cls_mean, "mean_rgs_norm": rgs_mean,
                          "mean_balanced_norm": 0.5 * (cls_mean + rgs_mean)}
        for trial in range(TRIALS):
            aggregate_rows.append({"method": method, "trial": trial + 1,
                                   "classification_tasks": counts["cls"], "regression_tasks": counts["rgs"],
                                   **{key: float(values[trial]) for key, values in curves[method].items()}})

    final_table, _, _ = reference.build_metric_rows(
        methods, final_scores, keys, {method: len(tasks) for method in methods},
        pooled_trial_norm=True, trial_pools_by_task=pools, drop_worst_frac=0.20,
    )
    for row in final_table:
        for key in ("mean_cls_norm", "mean_rgs_norm", "mean_balanced_norm"):
            if not math.isclose(row[key], curves[row["variant"]][key][-1], abs_tol=1e-12):
                raise ValueError("Curve endpoint disagrees with reference leaderboard")
    final_table.sort(key=lambda row: -row["mean_balanced_norm"])
    final_rows = [{"rank": rank, "method": row["variant"], "tasks": row["datasets"],
                   **{key: row[key] for key in ("mean_cls_norm", "mean_rgs_norm", "mean_balanced_norm")}}
                  for rank, row in enumerate(final_table, 1)]
    progress_rows, progress = progress_snapshot(indexes, tasks)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    draw_plot(curves, methods, counts, out, timestamp)
    for filename, rows in [("convergence_by_trial.csv", aggregate_rows),
                           ("normalized_task_curves.csv", task_rows),
                           ("normalization_scales.csv", scales),
                           ("final_scores.csv", final_rows),
                           ("progress_tasks.csv", progress_rows)]:
        write_csv(out / filename, rows)
    metadata = {"generated_at": timestamp, "methods": methods, "tasks": len(tasks),
                "datasets": len({task["dataset"] for task in tasks}), "task_types": dict(counts),
                "seed": 1, "attempts": TRIALS, "reference_script": str(REFERENCE),
                "reference_script_sha256": digest(REFERENCE.read_bytes()),
                "reference_table": str(REFERENCE_CSV), "reference_table_sha256": digest(REFERENCE_CSV.read_bytes()),
                "manifest_sha256": digest(manifest), "scale_pool_methods": methods,
                "drop_worst_fraction": 0.20, "classification_weight": 0.5, "regression_weight": 0.5,
                "verified_evaluations": len(task_rows), "endpoint_matches_reference": True,
                "ckpt32_deep_audit": {"path": str(CKPT32_AUDIT), "sha256": digest(CKPT32_AUDIT.read_bytes())}
                if verified_ckpt32 else None,
                "progress": progress, "sources": sources,
                "task_indexes": {name: {"sha256": digest(raw), "updated_at": indexes[name]["updated_at"]}
                                 for name, raw in index_bytes.items()}}
    (out / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, raw in index_bytes.items():
        (out / f"task_index_{name}.json").write_bytes(raw)
    method_text = ", ".join(LABELS[method] for method in methods)
    readme = f"""# ML convergence report

Generated: {timestamp}

Methods: {method_text}. Each has 132/132 clean seed-1 runs of 100 attempts.
Coverage: 77 datasets, 90 classification tasks, 42 regression tasks.

## Calculation

Uses `normalize_from_pooled_drop_worst` from `{REFERENCE}` directly, matching
the calculation behind `{REFERENCE_CSV}`.

For each task, pool all 100 measured validation scores from each plotted method.
Sort higher-is-better scores ascending, remove the first floor(0.20 * pool size)
when setting the scale, and take the remaining minimum L and maximum H.
At attempt t, B(t) is the maximum actual score measured through attempt t.
The plotted task score is clip((B(t) - L) / (H - L), 0, 1).
The same L and H apply to every method and every attempt on that task.

Classification uses balanced accuracy; regression uses negative MSE.
At every attempt, average normalized scores over the 90 classification tasks
and separately over the 42 regression tasks. The balanced score is
0.5 * classification_mean + 0.5 * regression_mean.
Each task is equally weighted within its type. This is not an equal-weight
mean over all 132 tasks and does not average algorithms within a dataset first.

Dropping the worst 20% only sets the reference scale. All tasks and all 100
attempts stay in the curves, including initial evaluations and duplicates.
These are actual validation results; acquisition predictions are not included.

## Interpretation and validation

- All {len(methods)} curves cover exactly the same 132 tasks at every point.
- Exactly {len(task_rows):,} finite measured results were checked, with matching
  algorithms, ordered trial indices 0-99, and correct saved best-so-far values.
- Every endpoint agrees with the original leaderboard's `build_metric_rows`.
- Approved completely successful legacy runs are included. Invalid archived
  ckpt32 runs and all partial runs are excluded from this full-coverage plot.
- Included ckpt32 trajectories must match the identities and hashes in
  `{CKPT32_AUDIT}`. Its 132 fresh runs passed the detailed audit.
- The ckpt32 curve uses the completed campaign `{CAMPAIGNS['original'].name}`.
  The newer `ml_test_20_fixed_ckpt32_retry5_20260929` campaign is not included.
- Transfer-method trajectories must match their scheduler and session identities,
  launch method/task/seed, and saved configurations. All trial states must be
  successful, with no pending evaluation.
- The score is relative to this report's pooled methods, not a known optimum.
  The old 30-task leaderboard uses a different task and method pool, so its
  numerical values cannot be compared directly with these 132-task scores.
- Adding a method changes the pooled scale. Recompute every curve together
  in a separate report directory when adding fully completed methods.
- Full trajectories set fixed retrospective display scales; future results
  are not supplied to an optimizer.
- One seed per task: no claim about variability across seeds. No confidence
  band is shown. The horizontal axis measures evaluation attempts, not elapsed
  time; machines, parallel workloads, and historical time limits differ.
- Progress files are a dated snapshot. Direct process liveness was checked
  separately; a saved status field alone is not proof of a live worker.

## Files

- `convergence_pooled_drop20pct_seed1.png` and `.pdf`: balanced and per-type plots.
- `convergence_by_trial.csv`: three mean-score columns for each method/attempt.
- `normalized_task_curves.csv`: actual, incumbent and normalized task scores.
- `normalization_scales.csv`: the pooled bounds for each of the 132 tasks.
- `final_scores.csv`: the final balanced leaderboard at attempt 100.
- `progress_tasks.csv`: current status and counts for every method/task.
- `audit.json`: source trajectories and checksums, reference checksums, progress.
- `task_index_*.json`: exact campaign index snapshots used for this report.

Reproduce:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python {Path(__file__).resolve()} --methods {' '.join(methods)} --out-dir /root/reports/ml_convergence_reproduced
```
"""
    (out / "README.md").write_text(readme)
    print(json.dumps({"generated_at": timestamp, "final_scores": final_rows,
                      "progress": progress, "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
