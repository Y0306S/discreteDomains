#!/usr/bin/env python3
"""Plot complete ML campaigns using the existing pooled drop-20% score."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import pickle
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BASE = Path("/root/data/cys/llmoptimizer_benchmark/benchmark_data")
REPO = Path("/root/blockdata/llmoptimizer_benchmark")
sys.path.insert(0, str(REPO / 'examples/benchmark'))
import ml_run_archive
CAMPAIGNS = {
    "original": BASE / "ml_test_20_fixed_48h_20260925",
    "transfer": BASE / "ml_test_20_fixed_fsbo_rgpe_20260928",
    "ckpt32_retry5": BASE / "ml_test_20_fixed_ckpt32_retry5_20260929",
}
METHOD_CAMPAIGNS = {"ckpt32": "ckpt32_retry5", "tpe": "original",
                    "lolbo": "original", "random_search": "original",
                    "fsbo": "transfer", "rgpe": "transfer", "ckpt32_previous": "original"}
PREVIOUS_AUDIT = Path('/root/reports/ckpt32_deep_audit_20260929/audit.json')
REFERENCE = REPO / "examples/benchmark/plot_mltest20_algo40_avg_rank.py"
REFERENCE_CSV = REPO / (
    "benchmark_data/real_hpo_v2_mltest20_algo40/analysis/avg_rank/"
    "mean_norm_table_pooled_drop20pct_seed1.csv"
)
LABELS = {"tpe": "TPE", "lolbo": "LOLBO", "random_search": "Random search",
          "ckpt32": "ckpt32 (retry5)", "fsbo": "FSBO", "rgpe": "RGPE",
          "ckpt32_previous": "ckpt32 (previous)"}
COLORS = {"tpe": "#1967A3", "lolbo": "#008A70", "random_search": "#C04459",
          "ckpt32": "#784CB0", "fsbo": "#B56D00", "rgpe": "#424242",
          "ckpt32_previous": "#557A22"}
TRIALS = 100


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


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
    raw = ml_run_archive.read_bytes(path)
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
    return perf, best, digest(raw), rows


def verify_ckpt32_record(record, rows, protocol):
    root = CAMPAIGNS["ckpt32_retry5"]
    key = record["task_id"]
    session = root / "sessions/ckpt32" / key
    state_raw = (root / "state/ckpt32" / (key + ".json")).read_bytes()
    progress_raw = (session / "progress.json").read_bytes()
    state, progress = json.loads(state_raw), json.loads(progress_raw)
    identity = record.get("run_id")
    if (not identity or identity != progress.get("identity")
            or identity != state.get("progress", {}).get("identity")
            or state.get("method") != "ckpt32" or task_key(state) != key
            or state.get("status") != "complete" or state.get("returncode") not in (0, None)
            or progress.get("status") != "complete" or not progress.get("clean_complete")
            or progress.get("pending") is not False
            or progress.get("attempts") != TRIALS or progress.get("successful") != TRIALS
            or progress.get("failed") != 0 or progress.get("trajectory") != record["trajectory"]
            or not Path(record["trajectory"]).is_relative_to(root / "outputs/ckpt32" / key)):
        raise ValueError("ckpt32 completion identity mismatch: " + key)
    command = state["command"]
    expected = {"--optimizer": "ptllm_tpe_qwen", "--seed": "1",
                "--task-type": state["task_type"], "--dataset": state["dataset"],
                "--algorithm": state["algorithm"], "--metric": state["metric"],
                "--qwen-adapter-path": protocol["adapter"],
                "--qwen-model-path": protocol["base_model"],
                "--llm-response-format": "json_only",
                "--hybrid-variant": "HPUCB_arm_p05_retry5"}
    for flag, value in expected.items():
        if command.count(flag) != 1 or command[command.index(flag) + 1] != value:
            raise ValueError("ckpt32 launch mismatch: " + key + " " + flag)

    # Load only the campaign's own trusted checkpoints and evaluation artifacts.
    checkpoint_raw = (session / "checkpoint.pkl").read_bytes()
    checkpoint = pickle.loads(checkpoint_raw)
    optimizer = checkpoint["optimizer"]
    if (checkpoint["identity"] != identity or checkpoint["pending"] is not None
            or checkpoint["trajectory"] != record["trajectory"]
            or not checkpoint["progress"]["clean_complete"]
            or len(optimizer["traj_rows"]) != TRIALS or optimizer["seed"] != 1
            or optimizer["evaluation_num_limit"] != TRIALS
            or optimizer["time_limit"] is not None or optimizer["use_mock_llm"]
            or optimizer["response_format"] != "json_only"
            or optimizer["llm_duplicate_policy"] != "history_tpe5"):
        raise ValueError("ckpt32 checkpoint identity or policy mismatch: " + key)
    log_raw = Path(state["log"]).read_bytes()
    log = log_raw.decode(errors="replace")
    marker = f"Verified 496/496 adapter tensors; sha256={protocol['adapter_sha256']}"
    if marker not in log or "missing adapter keys" in log.lower():
        raise ValueError("ckpt32 adapter loading not verified: " + key)

    evaluation_hashes, limits = [], Counter()
    for trial, row in enumerate(rows):
        saved = optimizer["traj_rows"][trial]
        config = json.loads(row["config_json"])
        if (config.get("algorithm") != state["algorithm"]
                or json.loads(saved["config_json"]) != config
                or int(saved["iter_idx"]) != trial or saved["stage"] != row["stage"]
                or not math.isclose(float(saved["perf"]), float(row["perf"]),
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"ckpt32 saved configuration/result mismatch: {key} trial {trial}")
        folder = session / "evaluations" / str(trial)
        execution_raw, result_raw = ((folder / "execution.json").read_bytes(),
                                     (folder / "result.pkl").read_bytes())
        execution, result = json.loads(execution_raw), pickle.loads(result_raw)
        if (execution["status"] != "completed" or execution["elapsed_seconds"] <= 0
                or execution["allowance_seconds"] not in (172800, 2400)
                or result["timeout"] or result["traceback"]
                or not math.isclose(float(result["result"]["objectives"][0]), -float(row["perf"]),
                                    rel_tol=1e-12, abs_tol=1e-12)
                or not math.isclose(float(result["elapsed_time"]), float(row["eval_time"]),
                                    rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f"ckpt32 evaluation artifact mismatch: {key} trial {trial}")
        limits[str(execution["allowance_seconds"])] += 1
        evaluation_hashes.append({"trial": trial, "execution_sha256": digest(execution_raw),
                                  "result_sha256": digest(result_raw)})
    return {"identity": identity, "state_sha256": digest(state_raw),
            "progress_sha256": digest(progress_raw), "checkpoint_sha256": digest(checkpoint_raw),
            "log_sha256": digest(log_raw), "adapter_tensors_verified_in_log": 496,
            "verified_successful_evaluations": TRIALS, "evaluation_limits_seconds": dict(limits),
            "evaluations": evaluation_hashes}


def verify_transfer_record(record):
    method, key = record["method"], record["task_id"]
    root = CAMPAIGNS["transfer"]
    state_path = root / "state" / method / (key + ".json")
    progress_path = root / "sessions" / method / key / "progress.json"
    state_raw, progress_raw = ml_run_archive.read_bytes(state_path), ml_run_archive.read_bytes(progress_path)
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
            if METHOD_CAMPAIGNS[record["method"]] != name:
                continue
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
    panels = [(fig.add_subplot(grid[0, :]), "mean_balanced_norm", "Mean normalized score: task-proportion weights (90/132 classification, 42/132 regression)"),
              (fig.add_subplot(grid[1, 0]), "mean_cls_norm", f"Classification: {counts['cls']} tasks"),
              (fig.add_subplot(grid[1, 1]), "mean_rgs_norm", f"Regression: {counts['rgs']} tasks")]
    x = np.arange(1, TRIALS + 1)
    for axis, key, title in panels:
        for method in methods:
            label = f"{LABELS[method]}: {curves[method]['mean_balanced_norm'][-1]:.4f}"
            axis.step(x, curves[method][key], where="post", label=label,
                      color=COLORS[method], linewidth=2.2)
        axis.set(xlim=(1, TRIALS), ylim=(0, 1.02), xlabel="Actual evaluation attempts",
                 ylabel="Normalized best-so-far score", title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        axis.grid(axis="y", alpha=0.22)
    panels[0][0].legend(loc="lower right", ncol=3, frameon=False, fontsize=9,
                        title="Final mean normalized score at evaluation 100", title_fontsize=9)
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


def add_ml_model_scores(score_rows, methods, keys, final_scores, pools, drop_fraction, reference):
    """Group the same task-level scores by evaluated ML algorithm."""
    by_method = {row["method"]: row for row in score_rows}
    model_rows = []
    for model in sorted({key.rsplit("/", 1)[-1] for key in keys}):
        model_keys = [key for key in keys if key.rsplit("/", 1)[-1] == model]
        n_cls = sum(key.startswith("cls/") for key in model_keys)
        n_rgs = len(model_keys) - n_cls
        if not n_cls or not n_rgs:
            raise ValueError("A balanced ML-model score requires both task types: " + model)
        rows, _, normalized = reference.build_metric_rows(
            methods, final_scores, model_keys, {method: len(model_keys) for method in methods},
            pooled_trial_norm=True, trial_pools_by_task=pools, drop_worst_frac=drop_fraction)
        for row in rows:
            method = row["variant"]
            summary = {"ml_model": model, "method": method, "tasks": len(model_keys),
                       "classification_tasks": n_cls, "regression_tasks": n_rgs,
                       "mean_norm": sum(normalized[key][method] for key in model_keys) / len(model_keys),
                       **{field: row[field] for field in (
                           "mean_cls_norm", "mean_rgs_norm", "mean_balanced_norm",
                           "avg_rank", "avg_rank_cls", "avg_rank_rgs")},
                       "avg_rank_balanced": 0.5 * (row["avg_rank_cls"] + row["avg_rank_rgs"])}
            summary["mean_type_balanced_norm"] = summary["mean_balanced_norm"]
            summary["mean_balanced_norm"] = summary["mean_norm"]
            summary["classification_weight"] = n_cls / len(model_keys)
            summary["regression_weight"] = n_rgs / len(model_keys)
            model_rows.append(summary)
            for field in ("tasks", "mean_norm", "mean_balanced_norm", "mean_type_balanced_norm", "avg_rank", "avg_rank_balanced"):
                by_method[method][f"{model}_{field}"] = summary[field]

    for method, overall in by_method.items():
        selected = [row for row in model_rows if row["method"] == method]
        if sum(row["tasks"] for row in selected) != len(keys):
            raise ValueError("ML-model groups do not partition the task manifest")
        for field in ("mean_norm", "avg_rank"):
            combined = sum(row[field] * row["tasks"] for row in selected) / len(keys)
            if not math.isclose(combined, float(overall[field]), rel_tol=0, abs_tol=1e-12):
                raise ValueError("ML-model groups disagree with overall " + field + ": " + method)
    return sorted(model_rows, key=lambda row: (row["ml_model"], -row["mean_norm"], row["method"]))


def add_average_rank_report(out):
    """Add ranks and model summaries from the audited score snapshot."""
    audit_path = out / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("score_weighting") != "task_proportion":
        original_hash = file_digest(audit_path)
        snapshot = out / ("audit_before_task_weighting_" + original_hash[:12] + ".json")
        if not snapshot.exists():
            snapshot.write_bytes(audit_path.read_bytes())
        if file_digest(snapshot) != original_hash:
            raise ValueError("Prior audit snapshot hash mismatch")
        audit["prior_score_audit"] = {"file": snapshot.name, "sha256": original_hash}
    methods = audit["methods"]
    keys = sorted({source["task_id"] for source in audit["sources"]})
    expected = {(source["method"], source["task_id"]) for source in audit["sources"]}
    if (len(keys) != 132 or audit["attempts"] != TRIALS or audit["seed"] != 1
            or expected != {(method, key) for method in methods for key in keys}
            or len(audit["sources"]) != len(expected)):
        raise ValueError("Rank input does not have complete, unique seed-1 coverage")
    if file_digest(REFERENCE) != audit["reference_script_sha256"]:
        raise ValueError("Reference ranking code changed since the score audit")
    spec = importlib.util.spec_from_file_location("reference_rank", REFERENCE)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    mi = {method: i for i, method in enumerate(methods)}
    ki = {key: i for i, key in enumerate(keys)}
    shape = (len(methods), len(keys), TRIALS)
    measured = np.full(shape, np.nan)
    incumbent = np.full(shape, np.nan)
    normalized_all = np.full(shape, np.nan)
    source_path = out / "normalized_task_curves.csv"
    with source_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            method, key, trial = row["method"], row["task_id"], int(row["trial"])
            if ((method, key) not in expected or not 1 <= trial <= TRIALS
                    or row["task_type"] != key.split("/")[0]):
                raise ValueError("Unexpected rank input identity: " + str(row))
            index = mi[method], ki[key], trial - 1
            if not np.isnan(measured[index]):
                raise ValueError("Duplicate method/task/trial in score snapshot")
            measured[index], incumbent[index] = float(row["measured_perf"]), float(row["best_so_far"])
            normalized_all[index] = float(row["normalized_best_so_far"])
    if not np.isfinite(measured).all() or not np.array_equal(incumbent, np.maximum.accumulate(measured, axis=2)):
        raise ValueError("Missing/nonfinite scores or inconsistent incumbents")
    cls = np.asarray([key.startswith("cls/") for key in keys])
    normalized_final = normalized_all[:, :, -1]
    if not np.isfinite(normalized_all).all():
        raise ValueError("Missing normalized scores")
    if int(cls.sum()) != 90 or int((~cls).sum()) != 42:
        raise ValueError("Unexpected classification/regression coverage")

    ranks = np.empty(shape)
    task_rows = []
    for k, key in enumerate(keys):
        for trial in range(TRIALS):
            scores = {method: float(incumbent[m, k, trial]) for m, method in enumerate(methods)}
            ranked = reference.task_ranks(scores)
            for m, method in enumerate(methods):
                ranks[m, k, trial] = ranked[method]
                task_rows.append({"method": method, "task_id": key, "task_type": key.split("/")[0],
                                  "trial": trial + 1, "best_so_far": scores[method], "task_rank": ranked[method]})
    expected_sum = len(methods) * (len(methods) + 1) / 2
    if not np.allclose(ranks.sum(axis=0), expected_sum) or not ((ranks >= 1) & (ranks <= len(methods))).all():
        raise ValueError("Invalid per-task rank allocation")

    # Independently check every case where the reference's 1e-12 tie tolerance
    # does not merge distinct floating-point scores.
    from scipy.stats import rankdata
    exact = rankdata(-incumbent, method="average", axis=0)
    differences = np.diff(np.sort(incumbent, axis=0), axis=0)
    separated = ~np.any((differences > 0) & (differences < 1e-12), axis=0)
    if not np.array_equal(ranks[:, separated], exact[:, separated]):
        raise ValueError("Ranks disagree with the independent SciPy calculation")
    final_raw = {(key, method): float(incumbent[m, k, -1])
                 for m, method in enumerate(methods) for k, key in enumerate(keys)}
    pools = {key: measured[:, k, :].ravel().tolist() for k, key in enumerate(keys)}
    reference_rows, _, reference_norm = reference.build_metric_rows(
        methods, final_raw, keys, {method: len(keys) for method in methods},
        pooled_trial_norm=True, trial_pools_by_task=pools, drop_worst_frac=audit["drop_worst_fraction"])
    expected_norm = np.asarray([[reference_norm[key][method] for key in keys] for method in methods])
    if not np.allclose(normalized_final, expected_norm, rtol=0, atol=1e-12):
        raise ValueError("Saved normalized endpoints disagree with the original benchmark")
    reference_final = {row["variant"]: row for row in reference_rows}
    curves, aggregate_rows = {}, []
    for m, method in enumerate(methods):
        cls_mean, rgs_mean = ranks[m, cls].mean(axis=0), ranks[m, ~cls].mean(axis=0)
        curves[method] = {"avg_rank": ranks[m].mean(axis=0), "avg_rank_cls": cls_mean,
                          "avg_rank_rgs": rgs_mean, "avg_rank_balanced": 0.5 * (cls_mean + rgs_mean)}
        for field in ("avg_rank", "avg_rank_cls", "avg_rank_rgs"):
            if not math.isclose(float(curves[method][field][-1]), reference_final[method][field], abs_tol=1e-12):
                raise ValueError("Rank endpoint disagrees with the original leaderboard")
        for trial in range(TRIALS):
            aggregate_rows.append({"method": method, "trial": trial + 1, "tasks": len(keys),
                                   **{field: float(values[trial]) for field, values in curves[method].items()}})
    with (out / "final_scores.csv").open(newline="") as stream:
        score_rows = list(csv.DictReader(stream))
    if len(score_rows) != len(methods) or {row["method"] for row in score_rows} != set(methods):
        raise ValueError("Final score table has different methods")
    positions = reference.task_ranks({method: -float(curves[method]["avg_rank"][-1]) for method in methods})
    for row in score_rows:
        method = row["method"]
        for field in ("mean_cls_norm", "mean_rgs_norm"):
            if not math.isclose(float(row[field]), reference_final[method][field], rel_tol=0, abs_tol=1e-12):
                raise ValueError("Existing final score disagrees with the audited snapshot: " + method)
        row.update({field: float(values[-1]) for field, values in curves[method].items()})
        row["avg_rank_position"] = positions[method]
        row["mean_norm"] = float(normalized_final[mi[method]].mean())
        row["mean_type_balanced_norm"] = reference_final[method]["mean_balanced_norm"]
        row["mean_balanced_norm"] = row["mean_norm"]
        row["classification_weight"] = int(cls.sum()) / len(keys)
        row["regression_weight"] = int((~cls).sum()) / len(keys)
    score_rows.sort(key=lambda row: (-row["mean_balanced_norm"], row["method"]))
    for position, row in enumerate(score_rows, 1):
        row["rank"] = position
    model_rows = add_ml_model_scores(score_rows, methods, keys, final_raw, pools,
                                    audit["drop_worst_fraction"], reference)
    final_rows = sorted(score_rows, key=lambda row: (row["avg_rank"], row["method"]))

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    score_curves, score_curve_rows = {}, []
    for m, method in enumerate(methods):
        matrix = normalized_all[m]
        cls_mean, rgs_mean = matrix[cls].mean(axis=0), matrix[~cls].mean(axis=0)
        score_curves[method] = {"mean_cls_norm": cls_mean, "mean_rgs_norm": rgs_mean,
                                "mean_balanced_norm": matrix.mean(axis=0),
                                "mean_type_balanced_norm": 0.5 * (cls_mean + rgs_mean)}
        weighted = (int(cls.sum()) * cls_mean + int((~cls).sum()) * rgs_mean) / len(keys)
        if not np.allclose(weighted, matrix.mean(axis=0), rtol=0, atol=1e-12):
            raise ValueError("Task weights disagree with direct task means: " + method)
        for trial in range(TRIALS):
            score_curve_rows.append({"method": method, "trial": trial + 1,
                "classification_tasks": int(cls.sum()), "regression_tasks": int((~cls).sum()),
                **{field: float(values[trial]) for field, values in score_curves[method].items()}})
    draw_plot(score_curves, [row["method"] for row in score_rows],
              {"cls": int(cls.sum()), "rgs": int((~cls).sum())}, out, timestamp)
    write_csv(out / "convergence_by_trial.csv", score_curve_rows)
    audit.update(classification_weight=int(cls.sum()) / len(keys), regression_weight=int((~cls).sum()) / len(keys),
                 score_weighting="task_proportion", score_weighting_updated_at=timestamp)
    audit["endpoint_matches_reference"] = False
    audit["per_task_normalized_endpoints_match_reference"] = True
    audit["endpoint_reference_note"] = "Per-task and per-type values match; the requested aggregate uses task proportions instead of the reference's 50/50 weights."
    if audit.get("ckpt32_comparison"):
        comparison = audit["ckpt32_comparison"]
        comparison["balanced_scores_by_budget"] = {str(budget): {
            method: float(score_curves[method]["mean_balanced_norm"][budget - 1])
            for method in ("ckpt32_previous", "ckpt32")} for budget in (3, 8, 30, 50, 100)}
        comparison["score_weighting"] = "task_proportion"
        (out / "ckpt32_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(12.8, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.45, 1], hspace=0.39, wspace=0.2)
    panels = [(fig.add_subplot(grid[0, :]), "avg_rank", "All 132 tasks: equal weight per task"),
              (fig.add_subplot(grid[1, 0]), "avg_rank_cls", "Classification: 90 tasks"),
              (fig.add_subplot(grid[1, 1]), "avg_rank_rgs", "Regression: 42 tasks")]
    x = np.arange(1, TRIALS + 1)
    for axis, field, title in panels:
        for row in final_rows:
            method = row["method"]
            axis.step(x, curves[method][field], where="post", color=COLORS[method], linewidth=2.0,
                      label=f"{LABELS[method]}: {curves[method]['avg_rank'][-1]:.3f}")
        axis.set(xlim=(1, TRIALS), ylim=(len(methods) + .1, .9), xlabel="Actual evaluation attempts",
                 ylabel="Average rank (lower is better)", title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        axis.set_yticks(range(1, len(methods) + 1))
        axis.grid(axis="y", alpha=.22)
    panels[0][0].legend(loc="upper left", ncol=3, frameon=False, fontsize=9,
                        title="Final average rank at evaluation 100", title_fontsize=9)
    fig.suptitle("ML test split: average rank across all 132 tasks", fontsize=17, y=.975)
    fig.text(.5, .932, f"Seed 1 | {len(methods)} methods | Raw best-so-far scores | Ties share ranks | Lower is better",
             ha="center", fontsize=10, color="#555555")
    fig.text(.5, .018, f"90 classification + 42 regression tasks. Generated {timestamp}.",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(top=.86, bottom=.09, left=.075, right=.975)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"average_rank_convergence_seed1.{extension}", dpi=180)
    plt.close(fig)
    for filename, rows in (("average_rank_by_task.csv", task_rows),
                           ("average_rank_by_trial.csv", aggregate_rows),
                           ("final_scores_by_ml_model.csv", model_rows),
                           ("average_rank_final.csv", final_rows), ("final_scores.csv", score_rows)):
        write_csv(out / filename, rows)
    rank_audit = {"generated_at": timestamp, "methods": methods, "tasks": len(keys), "attempts": TRIALS,
                  "input_curves_sha256": file_digest(source_path), "source_audit_sha256": file_digest(audit_path),
                  "reference_script_sha256": file_digest(REFERENCE), "script_sha256": file_digest(Path(__file__)),
                  "ranking_function": "task_ranks", "tie_absolute_tolerance": 1e-12,
                  "primary_weighting": "Equal weight per dataset-algorithm task across all 132 tasks",
                  "ranked_task_trial_pairs": len(keys) * TRIALS,
                  "independent_scipy_pairs_checked": int(separated.sum()),
                  "near_tie_pairs_using_reference_tolerance": int((~separated).sum()),
                  "endpoint_matches_reference": True,
                  "normalized_endpoints_match_reference": True,
                  "normalization_drop_worst_fraction": audit["drop_worst_fraction"],
                  "ml_model_tasks": {row["ml_model"]: row["tasks"] for row in model_rows},
                  "ml_model_summary_rows": len(model_rows),
                  "ml_model_weighted_totals_match_overall": True,
                  "scope": "Derived from the saved audited score snapshot; no new training-lineage or live-worker audit."}
    (out / "average_rank_audit.json").write_text(json.dumps(rank_audit, indent=2) + "\n")
    section = """<!-- average-rank:start -->
## Average Rank

`average_rank_convergence_seed1.png` and `.pdf` show average rank at every
evaluation, using the original benchmark's `task_ranks` function on raw
best-so-far validation scores. Rank 1 is best. Ties share the average occupied
rank with the reference's absolute 1e-12 tolerance. Normalization/clipping and
the drop-20% rule are not applied to ranking.

The primary `avg_rank` weights all 132 dataset-algorithm tasks equally.
`avg_rank_cls` and `avg_rank_rgs` report the 90/42 task subsets.
`avg_rank_balanced` is an optional statistic giving the two task types 50%
weight each. The primary metrics use equal task weights. No dataset-first averaging is used.

`final_scores.csv` now includes these columns and `avg_rank_position`; its
existing `rank` column and ordering refer to the task-weighted normalized score.
`average_rank_final.csv` is sorted by average rank.
`average_rank_by_trial.csv` holds mean-rank curves, and
`average_rank_by_task.csv` contains every task-level rank and raw incumbent.
`average_rank_audit.json` records input hashes and independent checks.

### Scores by ML Model

At evaluation 100, `final_scores.csv` also reports each evaluated ML algorithm
(AdaBoost, CatBoost, Extra Trees, Gradient Boosting, LightGBM, Random Forest,
and XGBoost) for every optimizer. Algorithm-prefixed columns are:

- `<algorithm>_tasks`: number of dataset-algorithm tasks in this subset.
- `<algorithm>_mean_norm`: mean normalized score, equal weight per task.
- `<algorithm>_mean_balanced_norm`: task-proportion score, equal to `mean_norm`.
- `<algorithm>_mean_type_balanced_norm`: legacy 50% classification + 50% regression score.
- `<algorithm>_avg_rank`: mean task rank, equal weight per task; lower is better.
- `<algorithm>_avg_rank_balanced`: 50% classification + 50% regression rank.

The unprefixed `mean_norm` is the equal-task mean over all 132 tasks; the
`mean_balanced_norm` and leaderboard ordering use task-proportion weighting.
The previous 50/50 score is retained as `mean_type_balanced_norm`.
`final_scores_by_ml_model.csv` contains the same breakdown in 49 rows, one per
optimizer/ML algorithm, with classification and regression counts and means.

These summaries reuse the original per-task pooled drop-20% normalization
across all seven optimizer variants. Grouping by ML algorithm does not change
the normalization bounds or task ranks. Each task contributes its best score
after 100 evaluations, not the mean score of its 100 evaluated configurations.
Weighted sums of the model groups are checked against the overall metrics.

Average rank measures relative ordering, not the size of score improvements.
Its curves can rise when competitors improve, even if a method's own best score
never worsens. Adding/removing methods changes ranks. These are one-seed
descriptive results; the ckpt32 training-lineage concerns documented in
`/root/reports/ml_test30_investigation_20261002/README.md` still apply.

Regenerate from this saved score report without accessing workers:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 22 /root/blockdata/miniconda3/envs/openbox_qwen_eval/bin/python build_convergence.py --rank-only --out-dir .
```
<!-- average-rank:end -->"""
    readme_path = out / "README.md"
    readme = readme_path.read_text()
    old_weighting = """At every attempt, average normalized scores over the 90 classification tasks
and separately over the 42 regression tasks. The balanced score is
0.5 * classification_mean + 0.5 * regression_mean.
Each task is equally weighted within its type. This is not an equal-weight
mean over all 132 tasks and does not average algorithms within a dataset first."""
    new_weighting = """At every attempt, the primary score (`mean_balanced_norm`) uses the actual
task proportions: (90/132) * classification_mean + (42/132) * regression_mean.
This equals the equal-weight mean over all 132 dataset-algorithm tasks.
The legacy 50/50 score is separately saved as `mean_type_balanced_norm`.
Within each ML algorithm, its own classification/regression task counts set
the corresponding weights. Algorithms are not averaged within a dataset first."""
    readme = readme.replace(old_weighting, new_weighting)
    readme = readme.replace(
        "Every endpoint agrees with the original leaderboard's `build_metric_rows`.",
        "Per-task normalized endpoints and per-type means agree with the original leaderboard. "
        "The primary aggregate now uses the requested task proportions.")
    provenance = ("\nThe pre-weighting `audit.json` is preserved under the filename in "
                  "`audit.json:prior_score_audit`, so earlier policy-plot hashes remain traceable.\n")
    if audit.get("prior_score_audit") and provenance.strip() not in readme:
        readme += provenance
    start, end = "<!-- average-rank:start -->", "<!-- average-rank:end -->"
    if start in readme and end in readme:
        before, rest = readme.split(start, 1)
        _, after = rest.split(end, 1)
        readme = before + section + after
    else:
        readme = readme.rstrip() + "\n\n" + section + "\n"
    readme_path.write_text(readme)
    return final_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["ckpt32_previous", "ckpt32", "tpe", "lolbo", "random_search", "fsbo", "rgpe"], choices=list(LABELS))
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--rank-only", action="store_true", help="Add ranks and ML-model summaries using the saved audited scores")
    args = parser.parse_args()
    if args.rank_only:
        print(json.dumps({"average_ranks": add_average_rank_report(args.out_dir)}, indent=2))
        return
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
        if name == "original":
            for record in indexes[name]["tasks"]:
                if record["method"] == "ckpt32":
                    record["method"] = "ckpt32_previous"
    manifest = (CAMPAIGNS["original"] / "tasks_132.json").read_bytes()
    if any(manifest != (root / "tasks_132.json").read_bytes() for root in CAMPAIGNS.values()):
        raise ValueError("Campaign task manifests differ")
    tasks = json.loads(manifest)
    keys = [task_key(task) for task in tasks]
    if len(tasks) != 132 or len(set(keys)) != 132:
        raise ValueError("Expected 132 unique dataset-algorithm tasks")
    counts = Counter(task["task_type"] for task in tasks)
    all_records = [record for name, index in indexes.items() for record in index["tasks"]
                   if METHOD_CAMPAIGNS[record["method"]] == name]
    records = {}
    for method in methods:
        selected = [record for record in all_records if record["method"] == method]
        if len(selected) != len(tasks) or {record["task_id"] for record in selected} != set(keys):
            raise ValueError("Incomplete or duplicate task coverage: " + method)
        records[method] = {record["task_id"]: record for record in selected}

    previous_approved = {}
    if "ckpt32_previous" in methods:
        previous_audit = json.loads(PREVIOUS_AUDIT.read_text())
        if not previous_audit["passed"] or previous_audit["errors"]:
            raise ValueError("Previous ckpt32 campaign did not pass its detailed audit")
        previous_approved = {record["task_id"]: record for record in previous_audit["tasks"]}
        if set(previous_approved) != set(keys):
            raise ValueError("Previous ckpt32 audit does not cover this task manifest")

    ckpt32_verification = None
    if "ckpt32" in methods:
        root = CAMPAIGNS["ckpt32_retry5"]
        protocol_raw = (root / "protocol.json").read_bytes()
        launch_raw = (root / "launch_verification.json").read_bytes()
        protocol, launch = json.loads(protocol_raw), json.loads(launch_raw)
        adapter_hash = file_digest(Path(protocol["adapter"]) / "adapter_model.safetensors")
        if (protocol["manifest_sha256"] != digest(manifest)
                or adapter_hash != protocol["adapter_sha256"]
                or not launch["passed"] or launch["all_target_preflights"] != len(tasks)
                or not launch["reports"]):
            raise ValueError("ckpt32 campaign provenance or preflight mismatch")
        for report in launch["reports"]:
            if (not report["passed"] or report["adapter_verification"]["sha256"] != adapter_hash
                    or report["adapter_verification"]["verified_tensors"] != 496
                    or not report["active_adapters"]):
                raise ValueError("ckpt32 launch adapter verification mismatch")
        ckpt32_verification = {"campaign": str(root), "protocol_sha256": digest(protocol_raw),
                              "launch_verification_sha256": digest(launch_raw),
                              "adapter_sha256": adapter_hash,
                              "scope": "Completion, identity, adapter-load evidence, checkpoint rows and actual evaluation results; no retrieval replay or training-lineage re-audit."}

    normalized = {method: [] for method in methods}
    pools, final_scores, sources, scales, task_rows = {}, {}, [], [], []
    for task, key in zip(tasks, keys):
        perfs, bests = {}, {}
        for method in methods:
            record = records[method][key]
            completion_validation = verify_transfer_record(record) if method in ("fsbo", "rgpe") else None
            perfs[method], bests[method], checksum, rows = read_trajectory(record)
            if method == "ckpt32":
                completion_validation = verify_ckpt32_record(record, rows, protocol)
            elif method == "ckpt32_previous":
                approved = previous_approved[key]
                if (approved["trajectory_sha256"] != checksum or approved["identity"] != record["run_id"]
                        or approved["trajectory"] != record["trajectory"]):
                    raise ValueError("Previous ckpt32 trajectory differs from its audited result: " + key)
                completion_validation = {"identity": approved["identity"],
                                         "detailed_audit": str(PREVIOUS_AUDIT)}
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
        if len(scales) % 12 == 0:
            print(f"Verified and normalized {len(scales)}/{len(tasks)} tasks", flush=True)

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
    paired, comparison = [], None
    if "ckpt32_previous" in methods and "ckpt32" in methods:
        for index, task in enumerate(tasks):
            key = task_key(task)
            old, new = final_scores[key, "ckpt32_previous"], final_scores[key, "ckpt32"]
            outcome = ("tie" if math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12)
                       else "retry5_better" if new > old else "previous_better")
            paired.append({"task_id": key, "task_type": task["task_type"], "previous_perf": old,
                           "retry5_perf": new, "outcome": outcome,
                           "previous_normalized": normalized["ckpt32_previous"][index][-1],
                           "retry5_normalized": normalized["ckpt32"][index][-1]})
        comparison = {"outcomes": dict(Counter(row["outcome"] for row in paired)),
                      "tie_tolerance": {"relative": 1e-9, "absolute": 1e-12},
                      "by_type": {kind: dict(Counter(row["outcome"] for row in paired
                                                       if row["task_type"] == kind)) for kind in counts},
                      "balanced_scores_by_budget": {str(budget): {method: float(curves[method]["mean_balanced_norm"][budget - 1])
                          for method in ("ckpt32_previous", "ckpt32")} for budget in (3, 8, 30, 50, 100)}}
        write_csv(out / "paired_previous_retry5.csv", paired)
        (out / "ckpt32_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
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
                "ckpt32_verification": ckpt32_verification,
                "previous_ckpt32_audit": {"path": str(PREVIOUS_AUDIT), "sha256": file_digest(PREVIOUS_AUDIT)}
                if previous_approved else None,
                "ckpt32_comparison": comparison,
                "method_campaigns": {method: str(CAMPAIGNS[METHOD_CAMPAIGNS[method]]) for method in methods},
                "progress": progress, "sources": sources,
                "task_indexes": {name: {"sha256": digest(raw), "updated_at": indexes[name]["updated_at"]}
                                 for name, raw in index_bytes.items()}}
    if ckpt32_verification:
        limits = Counter()
        for source in sources:
            if source["method"] == "ckpt32":
                limits.update(source["completion_validation"]["evaluation_limits_seconds"])
        ckpt32_verification["evaluation_limits_seconds"] = dict(limits)
        ckpt32_verification["verified_successful_evaluations"] = TRIALS * len(tasks)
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
- The retry5 curve uses `{CAMPAIGNS['ckpt32_retry5'].name}`. The separate previous
  ckpt32 curve uses the verified `{CAMPAIGNS['original'].name}` campaign.
  Both are shown together; all seven curves share newly recomputed pooled bounds.
- Every previous ckpt32 trajectory must match its identity, path and hash in
  `{PREVIOUS_AUDIT}`. The invalid historical adapter runs are not included.
- `paired_previous_retry5.csv` compares final measured results task by task.
  `ckpt32_comparison.json` records win/tie/loss counts and scores at several budgets.
  This comparison does not isolate the retry policy: the campaigns also changed
  PUCB priors and runtime policy, and each has only one stochastic run per task.
- Every included ckpt32 trajectory matches its scheduler, progress identity,
  saved checkpoint configurations/results, and all 100 actual evaluation result
  artifacts. Adapter hashes and 496/496 tensor-load evidence are verified.
  This is a completion/result audit; retrieval and training lineage are not
  re-audited by this plotting script. The older campaign's audit is not reused.
- ckpt32 retains completed work across the authorized timeout change: earlier
  evaluations used 172,800 seconds and later resumed work used 2,400 seconds.
  The exact evaluation counts per limit are recorded in `audit.json`.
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
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH={CAMPAIGNS['ckpt32_retry5'] / 'code'} taskset -c 22 /root/blockdata/miniconda3/envs/openbox_qwen_eval/bin/python {Path(__file__).resolve()} --methods {' '.join(methods)} --out-dir /root/reports/ml_convergence_reproduced
```
"""
    (out / "README.md").write_text(readme)
    average_ranks = add_average_rank_report(out)
    with (out / "final_scores.csv").open(newline="") as stream:
        final_rows = list(csv.DictReader(stream))
    comparison_path = out / "ckpt32_comparison.json"
    if comparison_path.exists():
        comparison = json.loads(comparison_path.read_text())
    print(json.dumps({"generated_at": timestamp, "final_scores": final_rows,
                      "average_ranks": average_ranks,
                      "ckpt32_comparison": comparison,
                      "progress": progress, "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
