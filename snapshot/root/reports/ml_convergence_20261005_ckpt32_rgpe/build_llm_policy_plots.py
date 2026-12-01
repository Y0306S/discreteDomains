#!/usr/bin/env python3
"""Add the completed LLM+RGPE campaign to the existing LLM policy plots."""

import csv
import importlib.util
import io
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parent
PREVIOUS = Path('/root/reports/ml_convergence_20261002_ckpt32_comparison')
METHOD = 'ckpt32_rgpe'
spec = importlib.util.spec_from_file_location('previous_policy_plots', PREVIOUS / 'build_llm_policy_plots.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
METHODS = (*prior.METHODS, METHOD)
LABELS = {**prior.LABELS, METHOD: 'ckpt32 (LLM+RGPE)'}
COLORS = {**prior.COLORS, METHOD: '#00899D'}
COUNT_FIELDS = (*prior.COUNT_FIELDS, 'rgpe_fallback_rounds', 'cooldown_rounds',
                'cooldown_overridden_llm_rounds', 'timeout_rounds')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def boolean(value):
    require(value in ('True', 'False'), 'Invalid saved boolean: ' + str(value))
    return value == 'True'


def read_rgpe_task(source):
    key, path = source['task_id'], Path(source['trajectory'])
    raw = path.read_bytes()
    require(prior.sha(raw) == source['trajectory_sha256'], 'Trajectory changed: ' + key)
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    require(len(rows) == 100 and [int(r['iter_idx']) for r in rows] == list(range(100)),
            'Incomplete round coverage: ' + key)
    seen, events, conversations = set(), [], []
    warm_duplicates = timeouts = 0
    for i, row in enumerate(rows):
        config = json.loads(row['config_json'])
        sig = prior.signature(config)
        status, perf = row['evaluation_status'], float(row['perf'])
        require(config['algorithm'] == key.rsplit('/', 1)[-1], 'Wrong algorithm: ' + key)
        require((status == 'SUCCESS' and math.isfinite(perf))
                or (status == 'TIMEOUT' and perf == -math.inf), 'Invalid result: ' + key)
        timeouts += status == 'TIMEOUT'
        require(int(row['round']) == i + 1, 'Round numbering mismatch: ' + key)
        if i < 3:
            require(row['selected_arm'] == row['configuration_source'] == row['stage'] == 'llm_warm_start'
                    and row['selection_reason'] == 'preset_warm_start'
                    and int(row['llm_attempt_count']) == 0, 'Unexpected warm start: ' + key)
            warm_duplicates += sig in seen
            seen.add(sig)
            continue
        require(sig not in seen, f'Adaptive evaluation repeats an earlier configuration: {key} round {i + 1}')
        selected, supplier = row['selected_arm'], row['configuration_source']
        require(selected in ('llm', 'rgpe') and supplier in ('llm', 'rgpe')
                and row['stage'] == supplier, 'Unknown or inconsistent arm: ' + key)
        cooldown = 10 <= i + 1 <= 20 and rows[i - 1]['selected_arm'] == 'llm'
        require(boolean(row['cooldown_active']) == cooldown, 'Cooldown state mismatch: ' + key)
        if i + 1 <= 8:
            require(selected == 'llm' and row['selection_reason'] == 'initial_llm_phase',
                    'Forced LLM phase mismatch: ' + key)
        else:
            require(row['pucb_proposed_arm'] in ('llm', 'rgpe'), 'Missing PUCB selection: ' + key)
            require(selected == ('rgpe' if cooldown else row['pucb_proposed_arm'])
                    and row['selection_reason'] == ('llm_cooldown' if cooldown else 'pucb'),
                    'Selection does not follow saved schedule: ' + key)
        counts = dict.fromkeys(COUNT_FIELDS, 0)
        counts.update(adaptive_rounds=1, llm_selected_rounds=int(selected == 'llm'),
                      llm_supplied_rounds=int(supplier == 'llm'), cooldown_rounds=int(cooldown),
                      cooldown_overridden_llm_rounds=int(cooldown and row['pucb_proposed_arm'] == 'llm'),
                      timeout_rounds=int(status == 'TIMEOUT'))
        conv_path = None
        exhausted = boolean(row['llm_retry_exhausted'])
        if selected == 'llm':
            conv_path = path.parent / 'llm_conversations' / f'trial_{i:04d}.json'
            conv_raw = conv_path.read_bytes()
            conv = json.loads(conv_raw)
            require(conv['trial'] == i and prior.signature(conv['normalized_config']) == sig
                    and conv['trial_state'] == (0 if status == 'SUCCESS' else 2)
                    and math.isclose(float(conv['objective']), -perf, rel_tol=1e-12, abs_tol=1e-12),
                    'Conversation/result mismatch: ' + str(conv_path))
            meta = conv['history_meta']
            require(meta['selected_arm'] == selected and meta['configuration_source'] == supplier
                    and meta['evaluation_status'] == status, 'Conversation metadata mismatch: ' + key)
            attempts = conv['llm_attempts']
            require(1 <= len(attempts) <= 5 and len(attempts) == int(row['llm_attempt_count'])
                    and [a['attempt'] for a in attempts] == list(range(len(attempts))),
                    'Invalid retry coverage: ' + key)
            duplicates, errors = [], 0
            for attempt in attempts:
                if 'error' in attempt:
                    errors += 1
                    duplicates.append(False)
                    continue
                duplicate = prior.signature(attempt['normalized_config']) in seen
                require(type(attempt.get('duplicate')) is bool and attempt['duplicate'] == duplicate,
                        'Duplicate flag disagrees with evaluated history: ' + str(conv_path))
                duplicates.append(duplicate)
            require(exhausted == (supplier == 'rgpe')
                    and (not exhausted or (len(attempts) == 5 and all(duplicates))),
                    'Retry exhaustion mismatch: ' + key)
            if supplier == 'llm':
                require('error' not in attempts[-1] and not duplicates[-1]
                        and prior.signature(attempts[-1]['normalized_config']) == sig,
                        'Evaluated configuration is not the accepted LLM response: ' + key)
            counts.update(llm_calls=len(attempts), duplicate_llm_calls=sum(duplicates),
                          llm_error_calls=errors, repeat_rounds=int(any(duplicates)),
                          first_proposal_repeat_rounds=int(duplicates[0]),
                          rgpe_fallback_rounds=int(supplier == 'rgpe'))
            conversations.append({'trial': i + 1, 'sha256': prior.sha(conv_raw)})
        else:
            require(supplier == 'rgpe' and not exhausted and int(row['llm_attempt_count']) == 0,
                    'RGPE-selected round has LLM activity: ' + key)
        events.append({'method': METHOD, 'task_id': key, 'trial': i + 1,
                       'selected_arm': selected, 'configuration_supplier': supplier,
                       **counts, 'conversation': str(conv_path) if conv_path else '',
                       'selection_reason': row['selection_reason'],
                       'pucb_proposed_arm': row['pucb_proposed_arm'], 'evaluation_status': status})
        seen.add(sig)
    require(timeouts == source['failed'] and 100 - timeouts == source['successful'],
            'Completion counts disagree: ' + key)
    return events, {'method': METHOD, 'task_id': key, 'trajectory': str(path),
                    'trajectory_sha256': prior.sha(raw), 'timeouts': timeouts,
                    'warm_start_duplicate_evaluations': warm_duplicates,
                    'conversation_directory': str(path.parent / 'llm_conversations'),
                    'conversations': conversations}


def aggregate(events, first, last):
    selected = [row for row in events if first <= row['trial'] <= last]
    counts = {key: sum(row[key] for row in selected) for key in COUNT_FIELDS}
    return {**counts, **prior.rates(counts),
            'rgpe_fallback_rate_given_llm': (counts['rgpe_fallback_rounds'] / counts['llm_selected_rounds']
                                           if counts['llm_selected_rounds'] else None)}


def draw(by_round, field, filename, title, ylabel):
    plt = prior.plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axis = plt.subplots(figsize=(12.8, 6.7))
    fig.subplots_adjust(top=.745, bottom=.17, left=.09, right=.975)
    for method in METHODS:
        rows = [row for row in by_round if row['method'] == method]
        x = [row['trial'] for row in rows]
        exact = [np.nan if row[field] is None else row[field] for row in rows]
        smooth = [np.nan if row['rolling5_' + field] is None else row['rolling5_' + field] for row in rows]
        axis.plot(x, exact, color=COLORS[method], linewidth=1, alpha=.3)
        axis.plot(x, smooth, color=COLORS[method], linewidth=2.4, label=LABELS[method])
    axis.axvspan(1, 3.5, color='#eeeeee', zorder=0)
    axis.axvspan(3.5, 8.5, color=COLORS[METHOD], alpha=.065, zorder=0)
    axis.axvspan(8.5, 20.5, color='#dddddd', alpha=.28, zorder=0)
    for boundary in (3.5, 8.5, 20.5):
        axis.axvline(boundary, color='#999999', linewidth=.7, linestyle=':')
    axis.set(xlim=(1, 100), ylim=(-.025, 1.025), xlabel='Evaluation round', ylabel=ylabel)
    axis.set_xticks([1, 4, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.grid(axis='y', alpha=.22)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.53, .825), ncol=3, frameon=False)
    fig.suptitle(title, fontsize=17, y=.97)
    fig.text(.5, .909, 'Same 132 ML test tasks | Seed 1 | Rounds 4-100 | Timeouts retain their round',
             ha='center', color='#555555')
    fig.text(.5, .865, 'LLM+RGPE: forced LLM in rounds 4-8; cooldown in 9-20; unrestricted PUCB from 21',
             ha='center', fontsize=10, color='#555555')
    fig.text(.5, .074, 'Faint: each round. Bold: trailing 5 rounds, pooled counts. Preset warm starts 1-3 excluded.',
             ha='center', fontsize=9, color='#555555')
    if field == 'duplicate_rate_per_llm_call':
        inactive = []
        for method in METHODS:
            last = max(row['trial'] for row in by_round
                       if row['method'] == method and row['llm_selected_rounds'])
            if last < 100:
                inactive.append(f'{LABELS[method]}: {last + 1}-100')
        footer = 'No LLM calls (' + '; '.join(inactive) + '). Exact repeat rates are undefined.'
    else:
        footer = 'Selection includes LLM choices that fall back to RGPE; it is measured after cooldown enforcement.'
    fig.text(.5, .038, footer, ha='center', fontsize=9, color='#555555')
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / f'{filename}.{extension}', dpi=180)
    plt.close(fig)


def main():
    csv.field_size_limit(16 * 1024 * 1024)
    audit_raw = (OUT / 'audit.json').read_bytes()
    audit = json.loads(audit_raw)
    sources = [row for row in audit['sources'] if row['method'] in METHODS]
    task_sets = [{row['task_id'] for row in sources if row['method'] == method} for method in METHODS]
    require(audit['seed'] == 1 and len(sources) == 396
            and all(len(keys) == 132 and keys == task_sets[0] for keys in task_sets),
            'Expected identical 132-task, seed-1 coverage for all three methods')
    events, provenance = [], []
    for n, source in enumerate(sources, 1):
        if source['method'] == METHOD:
            task_events, evidence = read_rgpe_task(source)
        else:
            task_events, evidence = prior.read_task(source)
            task_events = [{**{key: 0 for key in COUNT_FIELDS}, **row,
                            'selection_reason': '', 'pucb_proposed_arm': '', 'evaluation_status': 'SUCCESS'}
                           for row in task_events]
        events.extend(task_events)
        provenance.append(evidence)
        if n % 24 == 0 or n == len(sources):
            print(f'Verified {n}/{len(sources)} trajectories and saved LLM conversations', flush=True)
    require(len(events) == 3 * 132 * 97, 'Missing task-round events')
    by_round, summaries, blocks, phases = [], [], [], []
    for method in METHODS:
        selected = [row for row in events if row['method'] == method]
        summaries.append({'method': method, 'tasks': 132, **aggregate(selected, 4, 100)})
        for trial in range(4, 101):
            current = aggregate(selected, trial, trial)
            require(current['adaptive_rounds'] == 132, 'Incorrect per-round denominator')
            rolling = aggregate(selected, max(4, trial - 4), trial)
            by_round.append({'method': method, 'trial': trial, **current,
                             **{'rolling5_' + key: value for key, value in rolling.items()}})
        for first in (4, *range(11, 100, 10)):
            last = 10 if first == 4 else first + 9
            blocks.append({'method': method, 'first_round': first, 'last_round': last,
                           **aggregate(selected, first, last)})
        for first, last in ((4, 8), (9, 20), (21, 100), (9, 100)):
            phases.append({'method': method, 'first_round': first, 'last_round': last,
                           **aggregate(selected, first, last)})
    previous = {row['method']: row for row in csv.DictReader((PREVIOUS / 'llm_policy_summary.csv').open())}
    for summary in summaries:
        if summary['method'] not in previous:
            continue
        for field in prior.COUNT_FIELDS:
            require(summary[field] == int(previous[summary['method']][field]),
                    'Existing campaign totals changed: ' + summary['method'] + ' ' + field)
    event_fields = ['method', 'task_id', 'trial', 'selected_arm', 'configuration_supplier',
                    *COUNT_FIELDS, 'conversation', 'selection_reason', 'pucb_proposed_arm', 'evaluation_status']
    events = [{key: row[key] for key in event_fields} for row in events]
    for filename, rows in (('llm_policy_task_rounds.csv', events), ('llm_policy_by_round.csv', by_round),
                           ('llm_policy_summary.csv', summaries), ('llm_policy_by_10round_block.csv', blocks),
                           ('llm_policy_by_phase.csv', phases)):
        prior.write_csv(OUT / filename, rows)
    draw(by_round, 'llm_selection_rate', 'llm_selection_rate_by_round',
         'LLM selection rate by evaluation round', 'Rounds selecting LLM')
    draw(by_round, 'duplicate_rate_per_llm_call', 'llm_repeat_rate_by_round',
         'LLM response repeat rate by evaluation round', 'Duplicate LLM calls / all LLM calls')
    metadata = {'generated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                'source_audit_sha256': prior.sha(audit_raw), 'script_sha256': prior.sha(Path(__file__).read_bytes()),
                'previous_script_sha256': prior.sha((PREVIOUS / 'build_llm_policy_plots.py').read_bytes()),
                'methods': list(METHODS), 'tasks_per_method': 132, 'warm_starts_excluded': 3,
                'selection_denominator': '132 tasks per round; selected_arm before proposal fallback, after cooldown',
                'repeat_plot_metric': 'duplicate_rate_per_llm_call',
                'repeat_definition': 'Duplicate LLM responses / all LLM calls, including retries and parse errors',
                'duplicate_definition': 'Complete normalized configuration matches an earlier evaluated configuration in the same task, including timeouts',
                'zero_denominator': 'Undefined, stored as null/empty and plotted as a gap',
                'smoothing': 'Trailing five evaluation rounds, ratio of pooled counts',
                'timeouts_preserve_rounds': True, 'retry_calls_create_extra_rounds': False,
                'duplicate_flags_rechecked_against_history': True, 'rgpe_schedule_verified': True,
                'previous_counts_unchanged': True, 'summaries': summaries, 'sources': provenance}
    (OUT / 'llm_policy_audit.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'summaries': summaries, 'rgpe_phases': [r for r in phases if r['method'] == METHOD],
                      'out_dir': str(OUT)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
