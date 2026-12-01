#!/usr/bin/env python3
"""Add the completed BOLT-ML campaign to the eight-method ML comparison (2026-10-07).

Raw per-attempt scores for the eight existing methods come from the audited
ml_convergence_20261005_ckpt32_rgpe snapshot (normalized_task_curves.csv). BOLT
trajectories are read from its archived runs. Scoring is unchanged: per-task pool of
all methods' finite measured scores, drop the lowest 20%, the benchmark's
normalize_from_pooled_drop_worst on best-so-far, task-proportion weighting, and
average ranks from the benchmark's task_ranks on raw best-so-far. Adding BOLT
changes the shared pools, so every method's normalized score is recomputed.
The 8-method table is first reproduced exactly as a check.
"""

import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PRIOR = Path("/root/reports/ml_convergence_20261005_ckpt32_rgpe")
BOLT = Path("/root/data/cys/baseline/campaigns/ml_bolt_132_20261005")
BENCH = Path("/root/blockdata/llmoptimizer_benchmark/examples/benchmark")
TRIALS = 100
CHECKPOINTS = (10, 25, 50, 100)
sys.path.insert(0, str(BENCH))
import ml_run_archive  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", BENCH / "plot_mltest20_algo40_avg_rank.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def load_prior():
    perf = defaultdict(dict)
    types = {}
    with (PRIOR / "normalized_task_curves.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            perf[row["method"]].setdefault(row["task_id"], [None] * TRIALS)[int(row["trial"]) - 1] = float(row["measured_perf"])
            types[row["task_id"]] = row["task_type"]
    return perf, types


def load_bolt(keys):
    index = json.loads((BOLT / "task_index.json").read_text())
    out, statuses = {}, Counter()
    for record in index["tasks"]:
        if record["method"] != "bolt_ml" or record.get("seed", 1) != 1:
            raise ValueError("Unexpected BOLT record: %s" % record["task_id"])
        if record["status"] not in ("complete", "complete_with_failures") or record["attempts"] != TRIALS:
            raise ValueError("Incomplete BOLT run: %s" % record["task_id"])
        with ml_run_archive.open_text(record["trajectory"], newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [int(r["iter_idx"]) for r in rows] != list(range(TRIALS)):
            raise ValueError("Expected one ordered row per attempt: %s" % record["task_id"])
        if any(r["algorithm"] != record["task_id"].split("/")[-1] for r in rows):
            raise ValueError("Wrong algorithm: %s" % record["task_id"])
        perf = np.asarray([float(r["perf"]) for r in rows])
        status = [r["evaluation_status"] for r in rows]
        timed_out = np.asarray([s == "TIMEOUT" for s in status])
        if (set(status) - {"SUCCESS", "TIMEOUT"} or int(timed_out.sum()) != record["failed"]
                or not (perf[timed_out] == -np.inf).all() or not np.isfinite(perf[~timed_out]).all()):
            raise ValueError("Unexpected result encoding: %s" % record["task_id"])
        if not np.allclose(np.maximum.accumulate(perf), [float(r["best_so_far"]) for r in rows], rtol=1e-12, atol=1e-12):
            raise ValueError("best_so_far mismatch: %s" % record["task_id"])
        out[record["task_id"]] = perf.tolist()
        statuses.update(status)
    if set(out) != set(keys):
        raise ValueError("BOLT task coverage differs from the comparison")
    return out, statuses


def score(perf, methods, keys, types):
    cls = [k for k in keys if types[k] == "cls"]
    w_cls = len(cls) / len(keys)
    norm = {m: np.zeros((len(keys), TRIALS)) for m in methods}
    ranks = {m: np.zeros((len(keys), TRIALS)) for m in methods}
    for i, key in enumerate(keys):
        pool = [v for m in methods for v in perf[m][key] if math.isfinite(v)]
        best = {m: np.maximum.accumulate(np.asarray(perf[m][key])) for m in methods}
        for t in range(TRIALS):
            scores = {m: float(best[m][t]) for m in methods}
            n = reference.normalize_from_pooled_drop_worst(scores, pool, drop_worst_frac=0.20)
            r = reference.task_ranks(scores)
            for m in methods:
                norm[m][i, t], ranks[m][i, t] = n[m], r[m]
    is_cls = np.asarray([types[k] == "cls" for k in keys])
    rows = []
    for m in methods:
        row = {"method": m}
        for t in CHECKPOINTS:
            row["mean_norm@%d" % t] = float(norm[m][:, t - 1].mean())
        row.update(mean_cls_norm=float(norm[m][is_cls, -1].mean()), mean_rgs_norm=float(norm[m][~is_cls, -1].mean()),
                   avg_rank=float(ranks[m][:, -1].mean()), avg_rank_cls=float(ranks[m][is_cls, -1].mean()),
                   avg_rank_rgs=float(ranks[m][~is_cls, -1].mean()))
        rows.append(row)
    rows.sort(key=lambda r: -r["mean_norm@100"])
    assert math.isclose(w_cls, 90 / 132)
    return rows, norm, ranks


def main():
    perf, types = load_prior()
    prior_methods = sorted(perf)
    keys = sorted(types)
    if len(keys) != 132 or any(len(perf[m]) != 132 for m in prior_methods):
        raise ValueError("Prior snapshot must cover 132 tasks for every method")
    # 1. Reproduce the published 8-method table.
    published = {r["method"]: r for r in csv.DictReader((PRIOR / "final_scores.csv").open())}
    check, _, _ = score(perf, prior_methods, keys, types)
    for row in check:
        p = published[row["method"]]
        if not (math.isclose(row["mean_norm@100"], float(p["mean_norm"]), abs_tol=1e-9)
                and math.isclose(row["avg_rank"], float(p["avg_rank"]), abs_tol=1e-9)):
            raise ValueError("Could not reproduce published scores for " + row["method"])
    # 2. Add BOLT.
    bolt, statuses = load_bolt(keys)
    perf["bolt_ml"] = bolt
    methods = prior_methods + ["bolt_ml"]
    rows, norm, ranks = score(perf, methods, keys, types)
    with (OUT / "final_scores_with_bolt.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Per-task head-to-head of BOLT against each method on final raw best-so-far.
    h2h = {}
    for m in prior_methods:
        b = np.asarray([max(bolt[k]) for k in keys])
        o = np.asarray([max(v for v in perf[m][k] if math.isfinite(v)) for k in keys])
        h2h[m] = {"bolt_wins": int((b > o + 1e-12).sum()), "ties": int((abs(b - o) <= 1e-12).sum()),
                  "bolt_losses": int((b < o - 1e-12).sum())}
    algo = defaultdict(list)
    for i, k in enumerate(keys):
        algo[k.split("/")[-1]].append(i)
    by_algo = {a: {m: round(float(norm[m][idx, -1].mean()), 4) for m in methods} for a, idx in sorted(algo.items())}
    summary = {"reproduced_published_8_method_table": True, "bolt_evaluation_status": dict(statuses),
               "methods": methods, "table": rows, "head_to_head_final": h2h, "final_norm_by_ml_algorithm": by_algo}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("reproduced_published_8_method_table", "bolt_evaluation_status")}))
    hdr = "%-16s %8s %8s %8s %8s %8s %8s %7s %7s %7s" % ("method", "n@10", "n@25", "n@50", "n@100", "cls", "rgs", "rank", "rk_cls", "rk_rgs")
    print(hdr)
    for r in rows:
        print("%-16s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %7.3f %7.3f %7.3f" % (
            r["method"], r["mean_norm@10"], r["mean_norm@25"], r["mean_norm@50"], r["mean_norm@100"],
            r["mean_cls_norm"], r["mean_rgs_norm"], r["avg_rank"], r["avg_rank_cls"], r["avg_rank_rgs"]))
    print("BOLT head-to-head (final best, per task):", json.dumps(h2h))
    print("By ML algorithm (final normalized):")
    for a, d in by_algo.items():
        print(" ", a, {m: d[m] for m in ("bolt_ml", "ckpt32_previous", "rgpe", "tpe")})


if __name__ == "__main__":
    main()
