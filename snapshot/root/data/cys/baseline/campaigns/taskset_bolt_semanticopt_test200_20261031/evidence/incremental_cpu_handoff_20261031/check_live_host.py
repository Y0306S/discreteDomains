import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
host = sys.argv[1]
settings = json.loads((ROOT / 'settings.json').read_text())
assert socket.gethostname() == settings['cpu_pools'][host]['hostname']
prefix = 'machine2' if host == 'LLMOptimizer2' else 'machine4'
source = Path('/root/data/cys/baseline/artifacts/taskset_llm_fsbo_test200_20261031')
state = json.loads((ROOT / f'services/released_cpu_handoff.{host}.json').read_text())
primary = set(settings['cpu_pools'][host]['cpus'][:settings['cpu_pools'][host]['max_new_workers']])
active_source = set()
for path in (source / 'workers').glob(prefix + '-*.json'):
    record = json.loads(path.read_text())
    if record.get('state') in ('running', 'starting'):
        active_source.update(record['cpus'])
rows = []
for row in state['workers']:
    pid = row['pid']
    process = Path(f'/proc/{pid}')
    args = (process / 'cmdline').read_bytes().split(b'\0')
    assert str(ROOT / 'services/released_cpu_worker.py').encode() in args
    assert os.sched_getaffinity(pid) == {row['cpu']}
    assert row['cpu'] not in primary | active_source
    donor = json.loads(Path(row['source_record']).read_text())
    assert donor['state'] == 'finished'
    assert all(e['returncode'] == 0 and e['evaluated'] == 100 for e in donor['events'])
    log = (ROOT / f"logs/worker.{host}.{row['index']}.log").read_text()
    assert '"event": "started"' in log
    assert 'Traceback (most recent call last)' not in log
    assert '"event": "paused"' not in log
    tokens_path = ROOT / f'services/admission_{host}_released/state.json'
    tokens = json.loads(tokens_path.read_text()).get('tokens', {}) if tokens_path.exists() else {}
    children = (process / f'task/{pid}/children').read_text().split()
    rows.append(dict(index=row['index'], pid=pid, cpu=row['cpu'],
        preferred_method=row['preferred_method'], source_worker=row['source_worker'],
        admitted=str(pid) in tokens, evaluator_children=[int(x) for x in children],
        log_study_events=log.count('A new study created')))
assert len({x['cpu'] for x in rows}) == len(rows)
assert len({x['source_worker'] for x in rows}) == len(rows)
assert len(rows) == state['additional_workers'] and state['state'] == 'complete'
report = dict(at=time.time(), host=host, status='passed', new_workers=len(rows),
    total_workers=settings['cpu_pools'][host]['max_new_workers']+len(rows),
    source_pool_still_running=json.loads((source / f'workers/{prefix}.pool.json').read_text())['state']=='running',
    workers=rows)
(ROOT / f'evidence/incremental_cpu_handoff_20261031/live.{host}.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report))
