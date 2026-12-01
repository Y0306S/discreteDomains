"""Audit and plot recorded RL-v14 arm selections and response repeats."""

import csv
import hashlib
import importlib.util
import io
import itertools
import json
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
RGPE = Path('/root/blockdata/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_rationale_20261007')
FSBO = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/ml_test_20_fixed_rl_v14_fsbo_minmax_20261009')
PREVIOUS = Path('/root/reports/ml_convergence_20261002_ckpt32_comparison/build_llm_policy_plots.py')
sys.path.insert(0, str(RGPE / 'code/examples/benchmark'))
import ml_run_archive as archive

spec = importlib.util.spec_from_file_location('previous_policy_plots', PREVIOUS)
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
plt, np = prior.plt, prior.np
CAMPAIGNS = {
    'rl_v14_rgpe': {'root': RGPE, 'bo': 'rgpe', 'label': 'RL-v14 + RGPE',
                   'warm': 'llm_warm_start', 'warm_reason': 'preset_warm_start', 'color': '#007D87'},
    'rl_v14_fsbo_bolt': {'root': FSBO, 'bo': 'fsbo', 'label': 'RL-v14 + FSBO min-max / BOLT starts',
                        'warm': 'bolt_warm_start', 'warm_reason': 'bolt_warm_start', 'color': '#B15C20'},
}
COUNT_FIELDS = (
    'adaptive_rounds', 'llm_selected_rounds', 'repeat_rounds',
    'first_proposal_repeat_rounds', 'llm_calls', 'duplicate_llm_calls',
    'llm_error_calls', 'bo_fallback_rounds', 'random_fallback_rounds',
    'llm_supplied_rounds', 'cooldown_rounds', 'cooldown_overridden_llm_rounds',
    'timeout_rounds', 'failed_rounds',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def boolean(value):
    require(value in ('True', 'False'), f'Invalid saved boolean: {value!r}')
    return value == 'True'


def snapshot(method, config):
    root = config['root']
    manifest_raw, protocol_raw = (root / 'tasks_132.json').read_bytes(), (root / 'protocol.json').read_bytes()
    tasks, protocol = json.loads(manifest_raw), json.loads(protocol_raw)
    keys = sorted(archive.task_key(task) for task in tasks)
    require(len(keys) == len(set(keys)) == 132, f'{method}: invalid task manifest')
    require(protocol['manifest_sha256'] == digest(manifest_raw) and protocol['seed'] == 1,
            f'{method}: invalid manifest identity or seed')
    sources = []
    for key in keys:
        path = root / 'sessions/ckpt32' / key / 'progress.json'
        raw = archive.read_bytes(path) if archive.exists(path) else None
        progress = json.loads(raw) if raw else {}
        count = progress.get('attempts', 0)
        require(type(count) is int and 0 <= count <= 100, f'{method}/{key}: invalid attempt count')
        sources.append({'method': method, 'task_id': key, 'progress_path': str(path),
                        'progress_sha256': digest(raw) if raw else None, 'progress': progress,
                        'attempts': count, 'snapshot_at': now()})
    return {'method': method, 'root': str(root), 'manifest_sha256': digest(manifest_raw),
            'protocol_sha256': digest(protocol_raw), 'adapter': protocol['adapter'],
            'adapter_sha256': protocol['adapter_sha256'], 'sources': sources}


def read_task(source, config):
    method, key, n = source['method'], source['task_id'], source['attempts']
    if not n:
        return [], {**source, 'evaluation_status_counts': {}, 'warm_start_duplicate_evaluations': 0}
    path = Path(source['progress']['trajectory'])
    require(f'/outputs/ckpt32/{key}/' in str(path), f'{method}/{key}: wrong trajectory identity')
    raw = archive.read_bytes(path)
    # The progress record defines the committed prefix even while a worker appends.
    rows = list(itertools.islice(csv.DictReader(io.StringIO(raw.decode())), n))
    require(len(rows) == n and [int(row['iter_idx']) for row in rows] == list(range(n)),
            f'{method}/{key}: incomplete or nonsequential committed prefix')
    seen, events, conversations, statuses = set(), [], [], Counter()
    warm_duplicates = 0
    for i, row in enumerate(rows):
        where = f'{method}/{key}/round-{i + 1}'
        cfg = json.loads(row['config_json'])
        sig = prior.signature(cfg)
        status, perf = row['evaluation_status'], float(row['perf'])
        require(int(row['round']) == i + 1 and cfg['algorithm'] == key.rsplit('/', 1)[-1],
                where + ': wrong round or algorithm')
        require((status == 'SUCCESS' and math.isfinite(perf)) or
                (status in ('TIMEOUT', 'FAILED', 'ERROR') and perf == -math.inf), where + ': invalid result')
        statuses[status] += 1
        if i < 3:
            require(row['selected_arm'] == row['stage'] == 'llm_warm_start'
                    and row['configuration_source'] == config['warm']
                    and row['selection_reason'] == config['warm_reason']
                    and int(row['llm_attempt_count']) == 0, where + ': unexpected warm-start record')
            warm_duplicates += sig in seen
            seen.add(sig)
            continue
        require(sig not in seen, where + ': adaptive evaluation repeats a prior configuration')
        bo, selected, supplier = config['bo'], row['selected_arm'], row['configuration_source']
        require(selected in ('llm', bo) and supplier in ('llm', bo, 'random'), where + ': unknown arm')
        require(row['stage'] == (selected if supplier == 'random' else supplier), where + ': inconsistent stage')
        cooldown = 10 <= i + 1 <= 20 and rows[i - 1]['selected_arm'] == 'llm'
        require(boolean(row['cooldown_active']) == cooldown, where + ': cooldown state mismatch')
        if i + 1 <= 8:
            require(selected == 'llm' and row['selection_reason'] == 'initial_llm_phase',
                    where + ': forced LLM phase mismatch')
        else:
            require(row['pucb_proposed_arm'] in ('llm', bo), where + ': missing PUCB choice')
            require(selected == (bo if cooldown else row['pucb_proposed_arm']) and
                    row['selection_reason'] == ('llm_cooldown' if cooldown else 'pucb'),
                    where + ': selection schedule mismatch')
        counts = dict.fromkeys(COUNT_FIELDS, 0)
        counts.update(adaptive_rounds=1, llm_selected_rounds=int(selected == 'llm'),
                      llm_supplied_rounds=int(supplier == 'llm'), cooldown_rounds=int(cooldown),
                      cooldown_overridden_llm_rounds=int(cooldown and row['pucb_proposed_arm'] == 'llm'),
                      timeout_rounds=int(status == 'TIMEOUT'), failed_rounds=int(status != 'SUCCESS'))
        exhausted, conv_path = boolean(row['llm_retry_exhausted']), None
        if selected == 'llm':
            conv_path = path.parent / 'llm_conversations' / f'trial_{i:04d}.json'
            conv_raw = archive.read_bytes(conv_path)
            conv = json.loads(conv_raw)
            require(conv['trial'] == i and prior.signature(conv['normalized_config']) == sig and
                    (conv['trial_state'] == 0) == (status == 'SUCCESS') and
                    math.isclose(float(conv['objective']), -perf, rel_tol=1e-12, abs_tol=1e-12),
                    where + ': conversation/result mismatch')
            meta, attempts = conv['history_meta'], conv['llm_attempts']
            require(meta['selected_arm'] == selected and meta['configuration_source'] == supplier and
                    meta['evaluation_status'] == status, where + ': conversation metadata mismatch')
            require(1 <= len(attempts) <= 5 and len(attempts) == int(row['llm_attempt_count']) and
                    [a['attempt'] for a in attempts] == list(range(len(attempts))),
                    where + ': invalid retry coverage')
            duplicates, errors = [], 0
            for j, attempt in enumerate(attempts):
                if 'error' in attempt:
                    require(j == len(attempts) - 1, where + ': error did not terminate retry loop')
                    errors += 1
                    duplicates.append(False)
                    continue
                duplicate = prior.signature(attempt['normalized_config']) in seen
                require(type(attempt.get('duplicate')) is bool and attempt['duplicate'] == duplicate,
                        where + ': duplicate flag disagrees with evaluated history')
                require(j == len(attempts) - 1 or duplicate, where + ': retried a unique response')
                duplicates.append(duplicate)
            require(exhausted == (supplier == bo) and
                    (not exhausted or (len(attempts) == 5 and all(duplicates))),
                    where + ': retry exhaustion mismatch')
            if supplier == 'llm':
                require(not errors and not duplicates[-1] and
                        prior.signature(attempts[-1]['normalized_config']) == sig,
                        where + ': evaluated config differs from accepted LLM response')
            if supplier == 'random':
                require(errors == 1 and 'random fallback' in row['note'], where + ': unexplained random fallback')
            counts.update(llm_calls=len(attempts), duplicate_llm_calls=sum(duplicates),
                          llm_error_calls=errors, repeat_rounds=int(any(duplicates)),
                          first_proposal_repeat_rounds=int(duplicates[0]), bo_fallback_rounds=int(supplier == bo),
                          random_fallback_rounds=int(supplier == 'random'))
            conversations.append({'round': i + 1, 'sha256': digest(conv_raw)})
        else:
            require(supplier == bo and not exhausted and int(row['llm_attempt_count']) == 0,
                    where + ': BO-selected round has unexpected LLM activity')
        events.append({'method': method, 'task_id': key, 'round': i + 1,
                       'selected_arm': selected, 'configuration_supplier': supplier,
                       'evaluation_status': status, 'selection_reason': row['selection_reason'],
                       'pucb_proposed_arm': row['pucb_proposed_arm'], **counts,
                       'conversation': str(conv_path) if conv_path else ''})
        seen.add(sig)
    require(statuses['SUCCESS'] == source['progress']['successful'] and
            n - statuses['SUCCESS'] == source['progress']['failed'], f'{method}/{key}: progress/result mismatch')
    prefix = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return events, {**source, 'trajectory': str(path), 'trajectory_bytes_sha256': digest(raw),
                    'committed_rows_sha256': digest(prefix), 'evaluation_status_counts': dict(statuses),
                    'warm_start_duplicate_evaluations': warm_duplicates, 'conversations': conversations}


def aggregate(events, first, last):
    selected = [row for row in events if first <= row['round'] <= last]
    counts = {key: sum(row[key] for row in selected) for key in COUNT_FIELDS}
    def ratio(num, den):
        return counts[num] / counts[den] if counts[den] else None
    return {**counts, 'llm_selection_rate': ratio('llm_selected_rounds', 'adaptive_rounds'),
            'duplicate_rate_per_llm_call': ratio('duplicate_llm_calls', 'llm_calls'),
            'repeat_rate_given_llm': ratio('repeat_rounds', 'llm_selected_rounds'),
            'first_proposal_repeat_rate_given_llm': ratio('first_proposal_repeat_rounds', 'llm_selected_rounds'),
            'bo_fallback_rate_given_llm': ratio('bo_fallback_rounds', 'llm_selected_rounds'),
            'llm_supplier_rate': ratio('llm_supplied_rounds', 'adaptive_rounds')}


def draw(by_round, summaries, field, filename, title, ylabel):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.0), gridspec_kw={'width_ratios': [1.45, 1]})
    fig.subplots_adjust(top=.71, bottom=.22, left=.07, right=.98, wspace=.26)
    for axis, (method, config), summary in zip(axes, CAMPAIGNS.items(), summaries):
        rows = [row for row in by_round if row['method'] == method]
        early = summary['max_committed_round'] < 20
        max_x = max(10, summary['max_committed_round']) if early else 100
        x = np.asarray([row['round'] for row in rows])
        exact = np.asarray([np.nan if row[field] is None else row[field] for row in rows])
        smooth = np.asarray([np.nan if row['rolling5_' + field] is None else row['rolling5_' + field] for row in rows])
        axis.plot(x, exact, color=config['color'], linewidth=1, alpha=.45,
                  marker='o' if early else None, markersize=4, label='Each round')
        axis.plot(x, smooth, color=config['color'], linewidth=2.5,
                  marker='o' if early else None, markersize=3, label='Trailing 5 rounds (pooled)')
        axis.axvspan(1, 3.5, color='#eeeeee', zorder=0)
        axis.axvspan(3.5, 8.5, color='#CFECDF', alpha=.6, zorder=0)
        axis.axvspan(8.5, min(20.5, max_x), color='#eeeeee', alpha=.6, zorder=0)
        for boundary in (3.5, 8.5, 20.5):
            if boundary < max_x:
                axis.axvline(boundary, color='#999999', linewidth=.6, linestyle=':')
        axis.set(xlim=(1, max_x), ylim=(-.045, 1.045), xlabel='Evaluation round', ylabel=ylabel)
        axis.set_xticks(list(range(1, max_x + 1)) if early else [1, 4, 10, 20, 40, 60, 80, 100])
        axis.set_yticks(np.linspace(0, 1, 6))
        axis.yaxis.set_major_formatter(prior.PercentFormatter(1, decimals=0))
        axis.grid(axis='y', alpha=.22)
        axis.set_title(config['label'], fontsize=12, loc='left', pad=34)
        if early:
            detail = (f"Early data: {summary['tasks_with_adaptive_rounds']}/132 tasks past warm starts; "
                      f"through round {summary['max_committed_round']}")
        else:
            detail = (f"{summary['tasks_with_evaluations']}/132 tasks observed; {summary['completed_tasks']} complete; "
                      f"{summary['committed_evaluations']:,} evaluations")
        axis.text(0, 1.065, detail, transform=axis.transAxes, fontsize=9, color='#555555')
        if early:
            active = [row for row in rows if row['adaptive_rounds']]
            coverage = ', '.join(f"{row['round']}:{row['adaptive_rounds']}" for row in active)
            axis.text(.5, -.23, 'Observed tasks per round (round:count): ' + (coverage or 'none'),
                      transform=axis.transAxes, ha='center', fontsize=8, color='#555555', wrap=True)
        else:
            counts = [row['adaptive_rounds'] for row in rows if row['adaptive_rounds']]
            axis.text(.5, -.23, f'Observed tasks per round: {min(counts)}-{max(counts)}; denominators saved in CSV',
                      transform=axis.transAxes, ha='center', fontsize=8, color='#555555')
    fig.suptitle(title, fontsize=17, y=.965)
    fig.text(.5, .91, 'Seed 1 | Same RL-v14 adapter | Separate campaigns; different warm starts and BO arms',
             ha='center', fontsize=10, color='#555555')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .88), ncol=2, frameon=False)
    definition = ('LLM selection is measured after cooldown and before proposal fallback.'
                  if field == 'llm_selection_rate' else
                  'Repeat rate includes every retry; malformed/error calls stay in the denominator and are counted separately.')
    fig.text(.5, .065, definition, ha='center', fontsize=9, color='#555555')
    fig.text(.5, .03, 'Warm starts 1-3 excluded. Green: forced LLM 4-8. Gray: cooldown 9-20. No observations = gap.',
             ha='center', fontsize=9, color='#555555')
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{filename}.{extension}', dpi=180)
    plt.close(fig)


def draw_both(by_round, summaries):
    draw(by_round, summaries, 'llm_selection_rate', 'llm_selection_rate_by_round',
         'LLM selection rate by evaluation round', 'LLM selections / observed task-rounds')
    draw(by_round, summaries, 'duplicate_rate_per_llm_call', 'llm_repeat_rate_by_round',
         'LLM response repeat rate by evaluation round', 'Duplicate responses / all LLM calls')


def render_saved():
    audit_path = OUT / 'llm_policy_audit.json'
    audit = json.loads(audit_path.read_text())
    with (OUT / 'llm_policy_by_round.csv').open(newline='') as stream:
        rows = [{key: value if key == 'method' else
                 None if value == '' else float(value) if 'rate' in key else int(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    draw_both(rows, audit['summaries'])
    audit.update(rendered_at=now(), plotting_script_sha256=digest(Path(__file__).read_bytes()))
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')


def main():
    csv.field_size_limit(2**30)
    started = now()
    snapshots = [snapshot(method, config) for method, config in CAMPAIGNS.items()]
    require(len({s['manifest_sha256'] for s in snapshots}) == 1 and
            len({s['adapter_sha256'] for s in snapshots}) == 1, 'Campaign manifests/adapters differ')
    events, evidence, summaries, by_round, phases = [], [], [], [], []
    for snap in snapshots:
        method, config = snap['method'], CAMPAIGNS[snap['method']]
        selected = []
        for index, source in enumerate(snap['sources'], 1):
            task_events, source_evidence = read_task(source, config)
            selected.extend(task_events)
            evidence.append(source_evidence)
            if index % 22 == 0:
                print(f'{method}: audited {index}/132 task histories', flush=True)
        events.extend(selected)
        sources = snap['sources']
        summary = {'method': method, 'tasks': len(sources),
                   'tasks_with_evaluations': sum(s['attempts'] > 0 for s in sources),
                   'tasks_with_adaptive_rounds': sum(s['attempts'] > 3 for s in sources),
                   'completed_tasks': sum(s['attempts'] == 100 for s in sources),
                   'committed_evaluations': sum(s['attempts'] for s in sources),
                   'max_committed_round': max(s['attempts'] for s in sources), **aggregate(selected, 4, 100)}
        require(summary['adaptive_rounds'] == sum(max(0, s['attempts'] - 3) for s in sources),
                f'{method}: missing committed adaptive rounds')
        summaries.append(summary)
        for trial in range(4, 101):
            exact, rolling = aggregate(selected, trial, trial), aggregate(selected, max(4, trial - 4), trial)
            require(exact['adaptive_rounds'] == sum(s['attempts'] >= trial for s in sources),
                    f'{method}: wrong denominator at round {trial}')
            # A trailing window must not extrapolate into unobserved/no-call rounds.
            for field in ('llm_selection_rate', 'duplicate_rate_per_llm_call'):
                if exact[field] is None:
                    rolling[field] = None
            by_round.append({'method': method, 'round': trial, **exact,
                             **{'rolling5_' + k: v for k, v in rolling.items()}})
        for first, last in ((4, 8), (9, 20), (21, 100), (9, 100)):
            phases.append({'method': method, 'first_round': first, 'last_round': last,
                           **aggregate(selected, first, last)})
    for filename, rows in (('llm_policy_task_rounds.csv', events), ('llm_policy_by_round.csv', by_round),
                           ('llm_policy_summary.csv', summaries), ('llm_policy_by_phase.csv', phases)):
        prior.write_csv(OUT / filename, rows)
    draw_both(by_round, summaries)
    audit = {'snapshot_started_at': started, 'generated_at': now(), 'seed': 1,
             'script_sha256': digest(Path(__file__).read_bytes()), 'previous_script_sha256': digest(PREVIOUS.read_bytes()),
             'archive_reader_sha256': digest(Path(archive.__file__).read_bytes()),
             'campaigns': [{k: v for k, v in snap.items() if k != 'sources'} for snap in snapshots],
             'selection_definition': 'LLM-selected rounds / committed observed task-rounds, after cooldown, before fallback',
             'repeat_definition': 'Duplicate calls / all LLM calls assigned to committed evaluations, including retries and errors',
             'duplicate_definition': 'Full normalized config matches an earlier evaluated config in this task, including failed/timeout attempts',
             'uncommitted_evaluations_and_orphan_calls_excluded': True,
             'warm_starts_excluded': 3, 'zero_denominator': 'null in JSON, empty CSV cell, gap on graph',
             'smoothing': 'Trailing five evaluation rounds; ratio of summed counts; gap when current denominator is zero',
             'checks': ['Manifest identity and shared adapter', 'Committed sequential evaluation prefix',
                        'Saved evaluation/config versus conversation', 'Duplicate flags independently rechecked',
                        'Every retry accounted for', 'Five-duplicate fallback', 'Forced LLM and cooldown schedule',
                        'Authoritative progress counts and each round denominator'],
             'summaries': summaries, 'sources': evidence}
    (OUT / 'llm_policy_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    summary_lines = []
    for s in summaries:
        def percent(value):
            return 'undefined' if value is None else f'{value:.2%}'
        summary_lines.append(f"| {CAMPAIGNS[s['method']]['label']} | {s['committed_evaluations']} | "
                             f"{s['llm_selected_rounds']}/{s['adaptive_rounds']} ({percent(s['llm_selection_rate'])}) | "
                             f"{s['duplicate_llm_calls']}/{s['llm_calls']} ({percent(s['duplicate_rate_per_llm_call'])}) |")
    readme = f'''# RL-v14 Selection and Response Repeats

Snapshot started {started}. Analysis finished {audit['generated_at']}.
The graphs have separate panels for RL-v14 + RGPE and the newly launched
RL-v14 + FSBO min-max with BOLT warm starts. Their different coverage does
not support a performance comparison. Both use the same RL-v14 adapter and
132-task test manifest, seed 1.

| Campaign | Actual evaluations | LLM selection | Repeated responses |
| --- | ---: | ---: | ---: |
{chr(10).join(summary_lines)}

## Definitions

- Selection at round t: tasks selecting LLM / tasks with a committed evaluation
  at round t. This is after forced selection/cooldown, before proposal fallback.
- Repeat rate: duplicate LLM responses / all LLM calls assigned to those rounds.
  It includes every retry. Four duplicates then one unique response = 80%;
  five duplicates then BO fallback = 100%. Errors count separately and remain
  in the denominator. This is not the fraction of rounds with any repeat.
- Duplicates match full normalized configs previously evaluated within the task,
  including warm starts, BO proposals, failed evaluations and timeouts.
- Warm starts 1-3 are excluded. Every actual evaluation, including a timeout,
  consumes a round. Retries do not create additional evaluation rounds.
- Pending evaluations and calls not attached to a committed evaluation are
  excluded. Incomplete tasks contribute only the rounds they have reached.
- Undefined rates are empty CSV cells and gaps, never zero. Bold curves are
  trailing-five-round ratios of pooled counts. Faint curves are exact rates.
- Rounds 4-8 force LLM, so 100% there is prescribed, not a learned preference.
  Rounds 9-20 enforce cooldown; ordinary PUCB operates from round 21.
- Each observed task has equal selection weight; each LLM call has equal repeat
  weight. No artificial classification/regression balancing is applied.

## Files

- `llm_selection_rate_by_round.png` and `.pdf`: selection graph.
- `llm_repeat_rate_by_round.png` and `.pdf`: response repeat graph.
- `llm_policy_by_round.csv`: all exact denominators and smoothed rates.
- `llm_policy_summary.csv`, `llm_policy_by_phase.csv`: pooled summaries.
- `llm_policy_task_rounds.csv`: task-level audited counts.
- `llm_policy_audit.json`: progress snapshots, source hashes and checks.

To refresh from live committed results, run this script with the evaluation
environment's Python. It reads loose and packed artifacts through the existing
archive API and does not modify any campaign files.
'''
    (OUT / 'README.md').write_text(readme)
    print(json.dumps({'summaries': summaries, 'phases': phases, 'output': str(OUT)}, indent=2), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--render-only']:
        render_saved()
    else:
        main()
