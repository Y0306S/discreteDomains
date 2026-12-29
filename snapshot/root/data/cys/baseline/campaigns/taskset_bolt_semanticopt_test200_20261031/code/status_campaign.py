"""Read-only campaign progress. Never treats paused or failed tasks as complete."""
import json
from pathlib import Path
import sqlite3
import time

ROOT=Path(__file__).resolve().parents[1]


def snapshot():
    output=dict(at=time.time(),root=str(ROOT),methods={},starts=dict(tasks_ready=0,generated=0,target=2000))
    for path in (ROOT/'starts').glob('*.sqlite'):
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=10) as db:
            try:
                output['starts']['generated']+=db.execute('SELECT count(*) FROM rounds').fetchone()[0]
                ready=db.execute("SELECT value FROM state WHERE key='completion'").fetchone()
                output['starts']['tasks_ready']+=bool(ready and json.loads(ready[0]))
            except sqlite3.OperationalError:pass
    for method in ['bolt','semanticopt']:
        stats=dict(tasks_started=0,tasks_complete=0,tasks_paused=0,tasks_stopped_at_user_limit=0,tasks_reached_round80=0,attempts=0,success=0,failure=0,timeout=0,evaluation_in_progress=0,paused=[])
        for path in (ROOT/'results'/method).glob('*.sqlite'):
            try:
                with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=10) as db:
                    db.execute('BEGIN')
                    values={k:json.loads(v) for k,v in db.execute("SELECT key,value FROM state WHERE key IN ('completion','paused','evaluation_started','evaluation_result')")}
                    stats['tasks_started']+=1
                    stats['tasks_complete']+=bool(values.get('completion'))
                    if (values.get('paused') or {}).get('kind') == 'operator_round_limit':
                        stats['tasks_stopped_at_user_limit']+=1
                    elif values.get('paused'):
                        stats['tasks_paused']+=1;stats['paused'].append(dict(task=path.stem,**values['paused']))
                    stats['evaluation_in_progress']+=bool(values.get('evaluation_started') and not values.get('evaluation_result'))
                    task_attempts=0
                    for row, in db.execute('SELECT payload FROM rounds'):
                        task_attempts+=1
                        result=json.loads(row);stats['attempts']+=1;stats[result['status']]+=1
                    stats['tasks_reached_round80']+=task_attempts>=80
            except sqlite3.OperationalError:pass
        output['methods'][method]=stats
    for name in ['handoff.json','round80_control.json','admission_LLMOptimizer2/state.json','admission_LLMOptimizer4/state.json']:
        path=ROOT/'services'/name
        if path.exists():output[name]=json.loads(path.read_text())
    return output


if __name__=='__main__':print(json.dumps(snapshot(),indent=2))
