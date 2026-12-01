#!/usr/bin/env python3
"""Compare recorded arm selections and LLM repeats in the two ckpt32 campaigns."""

import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = ("ckpt32_previous", "ckpt32")
LABELS = {"ckpt32_previous": "ckpt32 (previous)", "ckpt32": "ckpt32 (retry5)"}
COLORS = {"ckpt32_previous": "#557A22", "ckpt32": "#784CB0"}
TRIALS = 100
WARM_STARTS = 3
WINDOW = 5
COUNT_FIELDS = (
    "adaptive_rounds", "llm_selected_rounds", "repeat_rounds", "first_proposal_repeat_rounds",
    "llm_calls", "duplicate_llm_calls", "llm_error_calls", "unrecorded_error_calls",
    "tpe_fallback_rounds", "random_fallback_rounds", "llm_supplied_rounds",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def signature(config):
    # Match the duplicate guard used by both saved campaign implementations.
    return tuple(sorted((str(k), str(v)) for k, v in config.items()))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rates(counts):
    def ratio(numerator, denominator):
        return counts[numerator] / counts[denominator] if counts[denominator] else None

    return {
        "llm_selection_rate": ratio("llm_selected_rounds", "adaptive_rounds"),
        "repeat_rate_given_llm": ratio("repeat_rounds", "llm_selected_rounds"),
        "first_proposal_repeat_rate_given_llm": ratio("first_proposal_repeat_rounds", "llm_selected_rounds"),
        "duplicate_rate_per_llm_call": ratio("duplicate_llm_calls", "llm_calls"),
        "tpe_fallback_rate_given_llm": ratio("tpe_fallback_rounds", "llm_selected_rounds"),
        "random_fallback_rate_given_llm": ratio("random_fallback_rounds", "llm_selected_rounds"),
        "llm_supplier_rate": ratio("llm_supplied_rounds", "adaptive_rounds"),
    }


def read_task(source):
    method, key = source["method"], source["task_id"]
    path = Path(source["trajectory"])
    raw = path.read_bytes()
    if sha(raw) != source["trajectory_sha256"]:
        raise ValueError("Trajectory changed since the completion audit: " + str(path))
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    if len(rows) != TRIALS or [int(row["iter_idx"]) for row in rows] != list(range(TRIALS)):
        raise ValueError("Unexpected evaluation coverage: " + key)
    seen, events, conversations = set(), [], []
    warm_duplicates = 0
    for i, row in enumerate(rows):
        config = json.loads(row["config_json"])
        sig = signature(config)
        if config["algorithm"] != key.rsplit("/", 1)[-1] or not math.isfinite(float(row["perf"])):
            raise ValueError("Wrong algorithm or invalid result: " + key)
        if i < WARM_STARTS:
            if row["stage"] != "llm_warm_start" or "preset warm-start" not in row["note"]:
                raise ValueError("Unexpected warm-start policy: " + key)
            warm_duplicates += sig in seen
            seen.add(sig)
            continue
        if sig in seen:
            raise ValueError(f"Adaptive evaluation duplicated a prior evaluation: {key} trial {i + 1}")
        # In the previous campaign, stage retains the selected arm even after
        # random fallback. Retry5 records the selected arm separately from stage.
        selected = row["stage"] if method == "ckpt32_previous" else row["selected_arm"]
        if selected not in ("llm", "tpe"):
            raise ValueError("Unknown selected arm: " + selected)
        supplier = ("random" if "random fallback" in row["note"] else row["stage"])
        if method == "ckpt32" and supplier != row["configuration_source"]:
            raise ValueError("Configuration supplier fields disagree: " + key)
        counts = dict.fromkeys(COUNT_FIELDS, 0)
        counts["adaptive_rounds"] = 1
        counts["llm_selected_rounds"] = int(selected == "llm")
        counts["llm_supplied_rounds"] = int(supplier == "llm")
        conv_path = None
        if selected == "llm":
            conv_path = path.parent / "llm_conversations" / f"trial_{i:04d}.json"
            conv_raw = conv_path.read_bytes()
            conversation = json.loads(conv_raw)
            if (conversation["trial"] != i or conversation["trial_state"] != 0
                    or signature(conversation["normalized_config"]) != sig
                    or not math.isclose(float(conversation["objective"]), -float(row["perf"]),
                                        rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError("Conversation does not match its evaluated trial: " + str(conv_path))
            attempts = conversation["llm_attempts"]
            duplicates, errors = [], 0
            for attempt in attempts:
                if "error" in attempt:
                    errors += 1
                    duplicates.append(False)
                    continue
                repeated = signature(attempt["normalized_config"]) in seen
                if type(attempt.get("duplicate")) is not bool or repeated != attempt["duplicate"]:
                    raise ValueError("Duplicate flag disagrees with prior evaluations: " + str(conv_path))
                duplicates.append(repeated)
            # Legacy exceptions are recorded in the round note, without an
            # attempt object for the failed call. Keep that inference explicit.
            unrecorded_error = int(method == "ckpt32_previous" and "random fallback after llm error:" in row["note"])
            if not attempts and not unrecorded_error:
                raise ValueError("LLM selection has no saved proposal or error: " + str(conv_path))
            counts.update({
                "llm_calls": len(attempts) + unrecorded_error,
                "duplicate_llm_calls": sum(duplicates),
                "llm_error_calls": errors + unrecorded_error,
                "unrecorded_error_calls": unrecorded_error,
                "repeat_rounds": int(any(duplicates)),
                "first_proposal_repeat_rounds": int(bool(duplicates and duplicates[0])),
                "tpe_fallback_rounds": int(supplier == "tpe"),
                "random_fallback_rounds": int(supplier == "random"),
            })
            if method == "ckpt32":
                exhausted = row["llm_retry_exhausted"].lower() == "true"
                if len(attempts) != int(row["llm_attempt_count"]) or not 1 <= len(attempts) <= 5:
                    raise ValueError("Retry attempt count mismatch: " + str(conv_path))
                if exhausted != (supplier == "tpe") or (exhausted and sum(duplicates) != 5):
                    raise ValueError("Retry exhaustion mismatch: " + str(conv_path))
            if supplier == "llm" and (not attempts or signature(attempts[-1]["normalized_config"]) != sig):
                raise ValueError("Evaluated LLM configuration differs from its proposal: " + str(conv_path))
            conversations.append({"trial": i + 1, "sha256": sha(conv_raw)})
        elif method == "ckpt32" and int(row["llm_attempt_count"] or 0) != 0:
            raise ValueError("TPE-selected round unexpectedly made an LLM call: " + key)
        events.append({"method": method, "task_id": key, "trial": i + 1,
                       "selected_arm": selected, "configuration_supplier": supplier,
                       **counts, "conversation": str(conv_path) if conv_path else ""})
        seen.add(sig)
    provenance = {"method": method, "task_id": key, "trajectory": str(path),
                  "trajectory_sha256": sha(raw), "warm_start_duplicate_evaluations": warm_duplicates,
                  "conversation_directory": str(path.parent / "llm_conversations"),
                  "conversations": conversations}
    return events, provenance


def aggregate(events, first, last):
    counts = {field: sum(row[field] for row in events if first <= row["trial"] <= last)
              for field in COUNT_FIELDS}
    return {**counts, **rates(counts)}


def draw_plot(out, by_round, field, filename, title, ylabel):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axis = plt.subplots(figsize=(11.8, 5.8))
    fig.subplots_adjust(top=.77, bottom=.16, left=.095, right=.975)
    for method in METHODS:
        rows = [row for row in by_round if row["method"] == method]
        x = [int(row["trial"]) for row in rows]
        exact = [np.nan if row[field] in (None, "") else float(row[field]) for row in rows]
        smooth = [np.nan if row["rolling5_" + field] in (None, "") else float(row["rolling5_" + field]) for row in rows]
        axis.plot(x, exact, color=COLORS[method], linewidth=1, alpha=.3)
        axis.plot(x, smooth, color=COLORS[method], linewidth=2.4, label=LABELS[method])
        if field == "duplicate_rate_per_llm_call" and method == "ckpt32_previous":
            last_selected = max(int(row["trial"]) for row in rows if int(row["llm_selected_rounds"]))
            if last_selected < TRIALS:
                axis.text(.66, .15, f"Previous: no LLM selections\nin rounds {last_selected + 1}-{TRIALS}",
                          transform=axis.transAxes, ha="center", fontsize=10, color="#666666")
    axis.axvspan(1, 3.5, color="#eeeeee", zorder=0)
    axis.axvline(3.5, color="#999999", linewidth=.8, linestyle=":")
    axis.set(xlim=(1, 100), ylim=(-.025, 1.025), xlabel="Evaluation round", ylabel=ylabel)
    axis.set_xticks([1, 4, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(axis="y", alpha=.22)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .865), ncol=2, frameon=False)
    fig.suptitle(title, fontsize=17, y=.98)
    fig.text(.5, .912, "Same 132 ML test tasks | Seed 1 | Adaptive rounds 4-100", ha="center", color="#555555")
    fig.text(.5, .055, "Faint: each round. Bold: trailing 5 rounds, pooled counts. Rounds 1-3 are preset warm starts.",
             ha="center", fontsize=9, color="#555555")
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{filename}.{extension}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    out = args.report_dir
    csv.field_size_limit(16 * 1024 * 1024)
    audit_raw = (out / "audit.json").read_bytes()
    audit = json.loads(audit_raw)
    sources = [row for row in audit["sources"] if row["method"] in METHODS]
    task_sets = {method: {row["task_id"] for row in sources if row["method"] == method} for method in METHODS}
    if (len(sources) != 264 or len(task_sets[METHODS[0]]) != 132 or audit["seed"] != 1
            or task_sets[METHODS[0]] != task_sets[METHODS[1]]):
        raise ValueError("Expected identical 132-task coverage for both methods")
    events, provenance = [], []
    for n, source in enumerate(sources, 1):
        task_events, task_provenance = read_task(source)
        events.extend(task_events)
        provenance.append(task_provenance)
        if n % 24 == 0:
            print(f"Verified {n}/{len(sources)} task trajectories and their LLM proposals", flush=True)
    if len(events) != 2 * 132 * 97:
        raise ValueError("Incomplete adaptive round coverage")
    by_round, summaries, blocks = [], [], []
    for method in METHODS:
        selected = [row for row in events if row["method"] == method]
        summaries.append({"method": method, "tasks": 132, **aggregate(selected, 4, 100)})
        for trial in range(4, TRIALS + 1):
            current = aggregate(selected, trial, trial)
            if current["adaptive_rounds"] != 132:
                raise ValueError("Per-round task denominator is not 132")
            rolling = aggregate(selected, max(4, trial - WINDOW + 1), trial)
            by_round.append({"method": method, "trial": trial, **current,
                             **{"rolling5_" + key: value for key, value in rolling.items()}})
        for first in (4, *range(11, 100, 10)):
            last = 10 if first == 4 else first + 9
            blocks.append({"method": method, "first_round": first, "last_round": last,
                           **aggregate(selected, first, last)})
    retry_review_path = Path("/root/reports/ckpt32_retry_review_20261002/audit.json")
    prior = json.loads(retry_review_path.read_text())["totals"]
    retry = next(row for row in summaries if row["method"] == "ckpt32")
    for field, prior_field in (("llm_selected_rounds", "selected_llm"), ("llm_calls", "llm_calls"),
                               ("duplicate_llm_calls", "duplicate_llm_calls"),
                               ("repeat_rounds", "turns_with_retries"),
                               ("tpe_fallback_rounds", "exhausted_llm_turns")):
        if retry[field] != prior[prior_field]:
            raise ValueError("New retry totals disagree with prior audit: " + field)
    for name, rows in (("llm_policy_task_rounds.csv", events), ("llm_policy_by_round.csv", by_round),
                       ("llm_policy_summary.csv", summaries), ("llm_policy_by_10round_block.csv", blocks)):
        write_csv(out / name, rows)
    draw_plot(out, by_round, "llm_selection_rate", "llm_selection_rate_by_round",
              "LLM selection rate by evaluation round", "Rounds selecting LLM")
    draw_plot(out, by_round, "duplicate_rate_per_llm_call", "llm_repeat_rate_by_round",
              "LLM response repeat rate by evaluation round", "Duplicate LLM calls / all LLM calls")
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    metadata = {"generated_at": timestamp, "source_audit_sha256": sha(audit_raw),
                "script_sha256": sha(Path(__file__).read_bytes()), "methods": list(METHODS),
                "tasks_per_method": 132, "rounds_per_method": 100, "warm_starts_excluded": 3,
                "selection_denominator": "132 dataset-algorithm tasks at each adaptive round",
                "repeat_plot_metric": "duplicate_rate_per_llm_call",
                "repeat_numerator": "Duplicate LLM calls, including every duplicate retry and an exhausted final attempt",
                "repeat_denominator": "All LLM calls in the plotted evaluation round, pooled across tasks",
                "any_repeat_round_metric": "repeat_rate_given_llm; supplementary CSV metric, not the plotted rate",
                "duplicate_definition": "Full normalized configuration matches a prior evaluated configuration in the same task",
                "zero_denominator": "Undefined: empty CSV cell and gap in the exact-round plot",
                "smoothing": "Trailing 5 rounds: ratio of summed counts, not mean of percentages",
                "retry_calls_create_extra_rounds": False, "retry_totals_match_prior_audit": True,
                "legacy_error_calls": "One additional failed call inferred from each legacy llm-error fallback note; separate count column",
                "duplicate_flags_rechecked_against_history": True, "summaries": summaries, "sources": provenance}
    (out / "llm_policy_audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    readme = """# LLM selection and repeats by evaluation round

Both completed ckpt32 campaigns cover the same 132 dataset-algorithm tasks,
seed 1, with 100 evaluated configurations per task. Rounds are displayed as
1-100; the underlying `iter_idx` is 0-99.

## Definitions

- Selection rate at round t = tasks selecting LLM at t / 132.
- Repeat rate at t = duplicate LLM calls at t / all LLM calls at t, pooled
  across tasks. The plotted CSV field is `duplicate_rate_per_llm_call`.
- Four duplicate responses followed by a successful fifth response give
  4/5 = 80%. Five duplicate responses followed by a TPE fallback give
  5/5 = 100%. A unique first response gives 0/1 = 0%.
- A duplicate matches a complete normalized configuration evaluated earlier in
  the same task, including warm starts and proposals originally supplied by TPE.
- Rejected proposals count as repeats. Retries do not create evaluation rounds.
- The three preset warm starts are excluded because PUCB does not select an arm
  there. Repeat rates with no LLM calls are undefined, not zero.
- Each task has equal weight in selection rate. Each LLM call has equal weight
  in repeat rate. No 50/50 task-type weighting is applied.

The second plot measures the fraction of LLM calls producing a repeated
configuration. The former plot used `repeat_rate_given_llm`, the fraction of
LLM-selected task-rounds with any repeat; that supplementary metric remains in
the CSVs alongside the first-call repeat rate. Malformed-response errors are
counted separately, remain in the total-call denominator, and are not duplicates.

## Evidence and interpretation

The previous campaign's `stage` records the selected arm even after a random
fallback. Retry5's `selected_arm` records the selected arm; `stage` and
`configuration_source` describe the evaluated supplier after fallback.
Counting only retry5's `stage == llm` would miss its selections that exhausted
five proposals before falling back to TPE.

Every trajectory is checked against the existing completion audit's SHA256.
Every selected round is matched to its saved `trial_NNNN.json` conversation,
configuration, objective and trial state. Each duplicate flag is independently
checked against all preceding evaluated configurations. Unlinked partial files
and extra attempt-specific conversation copies are not counted as new rounds.

Legacy malformed calls lack their own attempt object. A separate
`unrecorded_error_calls` column records the one failed call inferred from each
legacy error-fallback note; this contributes to the total-call denominator.
The duplicate numerator uses directly recorded duplicate proposals.

Thin faint lines show the exact fraction at each round. Bold lines show a
trailing 5-round ratio of pooled counts. For repeat rate, this is summed duplicate
calls divided by summed LLM calls, not an average of task or round percentages.
These are descriptive comparisons: priors, retry policies and runtime policies
differ between the campaigns. Neither plot isolates a causal effect of retries.

## Files

- `llm_selection_rate_by_round.png` / `.pdf`: observed arm-selection rates.
- `llm_repeat_rate_by_round.png` / `.pdf`: duplicate LLM calls divided by all LLM calls.
- `llm_policy_by_round.csv`: exact and trailing-5-round counts and rates.
- `llm_policy_summary.csv`: totals across adaptive rounds 4-100.
- `llm_policy_by_10round_block.csv`: pooled rates in ten-round blocks (first 4-10).
- `llm_policy_task_rounds.csv`: one row per method/task/adaptive evaluation.
- `llm_policy_audit.json`: source hashes, checks, definitions and totals.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 22 /root/blockdata/miniconda3/envs/openbox_qwen_eval/bin/python build_llm_policy_plots.py
```
"""
    (out / "LLM_POLICY_PLOTS.md").write_text(readme)
    print(json.dumps({"summaries": summaries, "out_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
