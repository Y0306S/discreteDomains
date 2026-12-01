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
    "ckpt32_retry5": BASE / "ml_test_20_fixed_ckpt32_retry5_20260929",
    "ckpt32_rgpe": REPO / "benchmark_data/ml_test_20_fixed_ckpt32_rgpe_20261002",
}
# Tasks executed on LLMOptimizer3 keep sessions/outputs in this mirror of the ckpt32_rgpe campaign.
RGPE_MIRROR = Path("/root/data/cys/logs/ckpt32_rgpe_llmoptimizer3_20261002")
METHOD_CAMPAIGNS = {"ckpt32": "ckpt32_retry5", "ckpt32_rgpe": "ckpt32_rgpe", "tpe": "original",
                    "lolbo": "original", "random_search": "original",
                    "fsbo": "transfer", "rgpe": "transfer"}
# The ckpt32_rgpe index labels its records "ckpt32"; rename them on load.
INDEX_METHOD_RENAMES = {"ckpt32_rgpe": {"ckpt32": "ckpt32_rgpe"}}
# Only these methods may contain evaluations that hit the per-evaluation limit.
TIMEOUT_METHODS = {"ckpt32_rgpe"}
REFERENCE = REPO / "examples/benchmark/plot_mltest20_algo40_avg_rank.py"
REFERENCE_CSV = REPO / (
    "benchmark_data/real_hpo_v2_mltest20_algo40/analysis/avg_rank/"
    "mean_norm_table_pooled_drop20pct_seed1.csv"
)
LABELS = {"tpe": "TPE", "lolbo": "LOLBO", "random_search": "Random search",
          "ckpt32": "ckpt32 (retry5)", "ckpt32_rgpe": "ckpt32 + RGPE",
          "fsbo": "FSBO", "rgpe": "RGPE"}
COLORS = {"tpe": "#1967A3", "lolbo": "#008A70", "random_search": "#C04459",
          "ckpt32": "#784CB0", "ckpt32_rgpe": "#000099", "fsbo": "#B56D00", "rgpe": "#424242"}
LINESTYLES = {"ckpt32_rgpe": (0, (5, 2))}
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
    allows_timeouts = record["method"] in TIMEOUT_METHODS
    statuses = ("complete", "reused_clean") + (("complete_with_failures",) if allows_timeouts else ())
    if (record["status"] not in statuses or record["attempts"] != TRIALS
            or record["successful"] + record["failed"] != TRIALS
            or (record["failed"] != 0) != (record["status"] == "complete_with_failures")
            or record.get("seed", 1) != 1):
        raise ValueError("Not a complete seed-1 run: " + str(record))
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
    if allows_timeouts:
        # A timed-out attempt consumes budget and is recorded as -inf; it never improves the incumbent.
        timed_out = np.asarray([r["evaluation_status"] == "TIMEOUT" for r in rows])
        if (any(r["evaluation_status"] not in ("SUCCESS", "TIMEOUT") for r in rows)
                or int(timed_out.sum()) != record["failed"]
                or not (perf[timed_out] == -np.inf).all() or not np.isfinite(perf[~timed_out]).all()):
            raise ValueError("Unexpected timeout encoding: " + str(path))
    elif not np.isfinite(perf).all():
        raise ValueError("Nonfinite result: " + str(path))
    best = np.maximum.accumulate(perf)
    if not np.isfinite(best[-1]):
        raise ValueError("No successful evaluation: " + str(path))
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


def verify_ckpt32_rgpe_record(record, rows, protocol):
    root = CAMPAIGNS["ckpt32_rgpe"]
    key = record["task_id"]
    state_raw = (root / "state/ckpt32" / (key + ".json")).read_bytes()
    state = json.loads(state_raw)
    # Remote tasks ran from the LLMOptimizer3 mirror; anything else must be local to the campaign.
    home = RGPE_MIRROR if state.get("host") == "LLMOptimizer3" else root
    session = home / "sessions/ckpt32" / key
    progress_raw = (session / "progress.json").read_bytes()
    progress = json.loads(progress_raw)
    identity, clean = record.get("run_id"), record["failed"] == 0
    if (not identity or identity != progress.get("identity")
            or identity != state.get("progress", {}).get("identity")
            or state.get("session") != str(session)
            or state.get("method") != "ckpt32" or task_key(state) != key
            or state.get("status") != record["status"] or state.get("returncode") not in (0, None)
            or progress.get("status") != record["status"] or progress.get("clean_complete") != clean
            or progress.get("pending") is not False
            or progress.get("attempts") != TRIALS or progress.get("successful") != record["successful"]
            or progress.get("failed") != record["failed"] or progress.get("trajectory") != record["trajectory"]
            or not Path(record["trajectory"]).is_relative_to(home / "outputs/ckpt32" / key)):
        raise ValueError("ckpt32_rgpe completion identity mismatch: " + key)
    command = state["command"]
    expected = {"--optimizer": "ptllm_rgpe_qwen", "--seed": "1",
                "--task-type": state["task_type"], "--dataset": state["dataset"],
                "--algorithm": state["algorithm"], "--metric": state["metric"],
                "--qwen-adapter-path": protocol["adapter"] if home == root else str(RGPE_MIRROR / "adapter"),
                "--qwen-model-path": protocol["base_model"] if home == root else str(RGPE_MIRROR / "base_model"),
                "--llm-response-format": "json_only",
                "--hybrid-variant": protocol["ckpt32_hybrid_variant"]}
    for flag, value in expected.items():
        if command.count(flag) != 1 or command[command.index(flag) + 1] != value:
            raise ValueError("ckpt32_rgpe launch mismatch: " + key + " " + flag)

    checkpoint_raw = (session / "checkpoint.pkl").read_bytes()
    checkpoint = pickle.loads(checkpoint_raw)
    optimizer = checkpoint["optimizer"]
    if (checkpoint["identity"] != identity or checkpoint["pending"] is not None
            or checkpoint["trajectory"] != record["trajectory"]
            or checkpoint["progress"]["clean_complete"] != clean
            or len(optimizer["traj_rows"]) != TRIALS or optimizer["seed"] != 1
            or optimizer["evaluation_num_limit"] != TRIALS
            or optimizer["time_limit"] is not None or optimizer["use_mock_llm"]
            or optimizer["response_format"] != "json_only"):
        raise ValueError("ckpt32_rgpe checkpoint identity or policy mismatch: " + key)
    log_raw = Path(state["log"]).read_bytes()
    log = log_raw.decode(errors="replace")
    marker = f"Verified 496/496 adapter tensors; sha256={protocol['adapter_sha256']}"
    if marker not in log or "missing adapter keys" in log.lower():
        raise ValueError("ckpt32_rgpe adapter loading not verified: " + key)

    evaluation_hashes, outcomes = [], Counter()
    for trial, row in enumerate(rows):
        saved = optimizer["traj_rows"][trial]
        config = json.loads(row["config_json"])
        if (config.get("algorithm") != state["algorithm"]
                or json.loads(saved["config_json"]) != config
                or int(saved["iter_idx"]) != trial or saved["stage"] != row["stage"]
                or not math.isclose(float(saved["perf"]), float(row["perf"]),
                                    rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"ckpt32_rgpe saved configuration/result mismatch: {key} trial {trial}")
        folder = session / "evaluations" / str(trial)
        execution_raw, result_raw = ((folder / "execution.json").read_bytes(),
                                     (folder / "result.pkl").read_bytes())
        execution, result = json.loads(execution_raw), pickle.loads(result_raw)
        if (execution["status"] != "completed" or execution["elapsed_seconds"] <= 0
                or execution["allowance_seconds"] != 2400 or result["traceback"]
                or not math.isclose(float(result["elapsed_time"]), float(row["eval_time"]),
                                    rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f"ckpt32_rgpe evaluation artifact mismatch: {key} trial {trial}")
        if row["evaluation_status"] == "TIMEOUT":
            if not result["timeout"] or result["result"] is not None or execution["elapsed_seconds"] < 2400:
                raise ValueError(f"ckpt32_rgpe timeout artifact mismatch: {key} trial {trial}")
        elif (result["timeout"] or not math.isclose(float(result["result"]["objectives"][0]),
                                                     -float(row["perf"]), rel_tol=1e-12, abs_tol=1e-12)):
            raise ValueError(f"ckpt32_rgpe evaluation result mismatch: {key} trial {trial}")
        outcomes[row["evaluation_status"].lower()] += 1
        evaluation_hashes.append({"trial": trial, "execution_sha256": digest(execution_raw),
                                  "result_sha256": digest(result_raw)})
    return {"identity": identity, "host": state.get("host"), "session": str(session),
            "state_sha256": digest(state_raw), "progress_sha256": digest(progress_raw),
            "checkpoint_sha256": digest(checkpoint_raw), "log_sha256": digest(log_raw),
            "adapter_tensors_verified_in_log": 496, "evaluation_outcomes": dict(outcomes),
            "evaluation_limits_seconds": {"2400": TRIALS}, "evaluations": evaluation_hashes}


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
    panels = [(fig.add_subplot(grid[0, :]), "mean_balanced_norm", "Balanced score: 50% classification + 50% regression"),
              (fig.add_subplot(grid[1, 0]), "mean_cls_norm", f"Classification: {counts['cls']} tasks"),
              (fig.add_subplot(grid[1, 1]), "mean_rgs_norm", f"Regression: {counts['rgs']} tasks")]
    x = np.arange(1, TRIALS + 1)
    for axis, key, title in panels:
        for method in methods:
            axis.step(x, curves[method][key], where="post", label=LABELS[method],
                      color=COLORS[method], linewidth=2.2, linestyle=LINESTYLES.get(method, "-"))
        axis.set(xlim=(1, TRIALS), ylim=(0, 1.02), xlabel="Actual evaluation attempts",
                 ylabel="Normalized best-so-far score", title=title)
        axis.set_xticks([1, 10, 20, 40, 60, 80, 100])
        axis.grid(axis="y", alpha=0.22)
    panels[0][0].legend(loc="lower right", ncol=min(len(methods), 4), frameon=False)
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
    parser.add_argument("--methods", nargs="+", default=["ckpt32", "ckpt32_rgpe", "tpe", "lolbo", "random_search", "fsbo", "rgpe"], choices=list(LABELS))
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
        renames = INDEX_METHOD_RENAMES.get(name, {})
        indexes[name]["tasks"] = [{**record, "method": renames.get(record["method"], record["method"])}
                                  for record in indexes[name]["tasks"]]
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

    rgpe_verification, rgpe_protocol = None, None
    if "ckpt32_rgpe" in methods:
        root = CAMPAIGNS["ckpt32_rgpe"]
        protocol_raw = (root / "protocol.json").read_bytes()
        launch_raw = (root / "launch_verification.json").read_bytes()
        mirror_protocol_raw = (RGPE_MIRROR / "protocol.json").read_bytes()
        rgpe_protocol, launch = json.loads(protocol_raw), json.loads(launch_raw)
        mirror_launch = json.loads((RGPE_MIRROR / "launch_verification.json").read_bytes())
        adapter_hash = file_digest(Path(rgpe_protocol["adapter"]) / "adapter_model.safetensors")
        mirror_adapter_hash = file_digest(RGPE_MIRROR / "adapter/adapter_model.safetensors")
        base_model_record = json.loads((RGPE_MIRROR / "base_model_sha256.json").read_bytes())
        if (rgpe_protocol["manifest_sha256"] != digest(manifest)
                or adapter_hash != rgpe_protocol["adapter_sha256"]
                or mirror_adapter_hash != rgpe_protocol["adapter_sha256"]
                or json.loads(mirror_protocol_raw).get("adapter_sha256") != rgpe_protocol["adapter_sha256"]
                or base_model_record["source"] != rgpe_protocol["base_model"]
                or not launch["passed"] or launch["tasks"] != len(tasks)
                or not launch["dataset_hashes_verified"] or not mirror_launch.get("task_claims_verified")
                or not mirror_launch.get("disjoint_worker_cpu_affinity")):
            raise ValueError("ckpt32_rgpe campaign provenance or preflight mismatch")
        rgpe_verification = {"campaign": str(root), "mirror": str(RGPE_MIRROR),
                             "protocol_sha256": digest(protocol_raw),
                             "mirror_protocol_sha256": digest(mirror_protocol_raw),
                             "launch_verification_sha256": digest(launch_raw),
                             "adapter_sha256": adapter_hash, "mirror_adapter_sha256": mirror_adapter_hash,
                             "hybrid_variant": rgpe_protocol["ckpt32_hybrid_variant"],
                             "scope": "Completion, identity, adapter-load evidence, checkpoint rows, actual evaluation results and timeout artifacts; mirrored base-model files were hash-checked at staging, not re-hashed here; no retrieval or RGPE-decision replay."}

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
            elif method == "ckpt32_rgpe":
                completion_validation = verify_ckpt32_rgpe_record(record, rows, rgpe_protocol)
            sources.append({**record, "trajectory_sha256": checksum,
                            "completion_validation": completion_validation})
            final_scores[key, method] = float(bests[method][-1])
        # Timed-out attempts have no measured score, so they do not enter the scale pool.
        pool = sorted(float(value) for method in methods for value in perfs[method] if np.isfinite(value))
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
                "ckpt32_rgpe_verification": rgpe_verification,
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
    timeout_tasks = []
    if rgpe_verification:
        outcomes = Counter()
        for source in sources:
            if source["method"] == "ckpt32_rgpe":
                outcomes.update(source["completion_validation"]["evaluation_outcomes"])
                if source["failed"]:
                    timeout_tasks.append((source["task_id"], source["successful"], source["failed"]))
        rgpe_verification["evaluation_outcomes"] = dict(outcomes)
        rgpe_verification["tasks_with_timeouts"] = [
            {"task_id": task_id, "successful": ok, "timed_out": failed} for task_id, ok, failed in timeout_tasks]
    (out / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name, raw in index_bytes.items():
        (out / f"task_index_{name}.json").write_bytes(raw)
    method_text = ", ".join(LABELS[method] for method in methods)
    timeout_section = ""
    if timeout_tasks:
        table = "\n".join(f"| {task_id} | {ok} | {failed} |" for task_id, ok, failed in timeout_tasks)
        timeout_section = f"""
## ckpt32 + RGPE timeouts

ckpt32 + RGPE ran a fresh campaign under a strict 2,400-second limit per evaluation.
An evaluation that hits the limit still consumes one of the 100 attempts. It has no
measured score, so it never improves best-so-far and is excluded from the pooled
scale. If the first attempt times out, the task scores 0 until the first success.

| Task | Successful | Timed out |
| --- | ---: | ---: |
{table}

Caveat: TPE, LOLBO and Random search ran under a 172,800-second per-evaluation
limit and ckpt32 (retry5) kept earlier work done under that limit, so their slow
configurations on these tasks completed (some took over 20,000 seconds) and count
as successes; each of those evaluations would have timed out under the strict limit.
On these three tasks the comparison is therefore not like-for-like.
"""
    readme = f"""# ML convergence report

Generated: {timestamp}

Methods: {method_text}. Each has 132/132 complete seed-1 runs of 100 attempts.
{"Every run is fully successful except the ckpt32 + RGPE timeouts listed below." if timeout_tasks else "Every run is fully successful."}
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
{timeout_section}
## Interpretation and validation

- All {len(methods)} curves cover exactly the same 132 tasks at every point.
- Exactly {len(task_rows):,} attempt results were checked, with matching
  algorithms, ordered trial indices 0-99, and correct saved best-so-far values.
- Every endpoint agrees with the original leaderboard's `build_metric_rows`.
- Approved completely successful legacy runs are included. Invalid archived
  ckpt32 runs and all partial runs are excluded from this full-coverage plot.
- The ckpt32 curve uses `{CAMPAIGNS['ckpt32_retry5'].name}`, replacing the older
  campaign. All curves and pooled normalization bounds are recomputed together.
- The dashed ckpt32 + RGPE curve uses `{CAMPAIGNS['ckpt32_rgpe'].name}`, a fresh
  run of all 132 tasks with the same ckpt32 adapter and the
  `{rgpe_protocol["ckpt32_hybrid_variant"] if rgpe_protocol else ""}` LLM/RGPE schedule. Tasks run on
  LLMOptimizer3 are read from `{RGPE_MIRROR}` and verified the same way, including
  the mirrored adapter hash. Every timed-out attempt is checked against its saved
  timeout result (no score, full 2,400 seconds used).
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
    print(json.dumps({"generated_at": timestamp, "final_scores": final_rows,
                      "progress": progress, "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
