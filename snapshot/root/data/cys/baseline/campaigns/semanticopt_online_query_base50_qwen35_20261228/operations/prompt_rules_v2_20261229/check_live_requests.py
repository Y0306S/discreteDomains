"""Read actual task journals to verify activation; never run inference or SQL."""
import json
from pathlib import Path
import sqlite3
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def main():
    recipe=json.loads((ROOT/'recipe.json').read_text())
    policy=json.loads((HERE/'policy.json').read_text())
    seen=[]
    for task in recipe['query']['test']:
        path=ROOT/'query/runs'/task/'observations.sqlite'
        if not path.exists():continue
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=10) as db:
            n=db.execute('SELECT count(*) FROM records').fetchone()[0]
            start=n//recipe['batch_policy']['size']*recipe['batch_policy']['size']
            row=db.execute('SELECT value FROM state WHERE key=?',
                           (f'batch_request_{start}_0',)).fetchone()
        if not row:continue
        request=json.loads(row[0]);content=json.loads(request['messages'][1]['content'])
        rules=content.get('query_plan_rules')
        if not rules:continue  # existing legacy batches replay unchanged
        assert rules['version']==policy['version'] and rules['policy_sha256']==policy['policy_sha256']
        symbols={name:int(symbol) for symbol,name in content['table_symbols'].items()}
        pairs=sorted([symbols[table],alias] for table,count in content['query_tables']
                     for alias in range(1,count+1))
        assert rules['allowed_table_alias_pairs']==pairs
        assert rules['table_occurrences']==len(pairs)
        assert rules['required_join_groups']==len(pairs)-1
        assert rules['required_plan_integers']==5*(len(pairs)-1)
        initial=content['fixed_random_initial_observations']
        assert len(initial)==50
        assert all(len(r['configuration']['plan'])==rules['required_plan_integers'] for r in initial)
        seen.append(dict(task=task,batch_start=start,version=rules['version'],
                         required_plan_integers=rules['required_plan_integers']))
    live=[]
    for host in ('LLMOptimizer4','LLMOptimizer5'):
        for suffix in ('','.extra'):
            p=ROOT/'operations'/(host+suffix+'.status.json')
            state=json.loads(p.read_text())
            assert time.time()-state['at']<60,(host,suffix,'stale supervisor')
            assert not state['stop_requested'],(host,suffix,'supervisor not resumed')
            live.extend(dict(host=host,task=w['task'],pid=w['pid']) for w in state['live'])
    assert seen,'No newly constructed v2 request observed yet'
    assert live and not (ROOT/'STOP').exists()
    result=dict(at=time.time(),status='live_requests_verified',
        policy=policy['version'],policy_sha256=policy['policy_sha256'],
        verified_new_request_tasks=len(seen),requests=seen,
        live_workers=len(live),workers=live,STOP_present=False)
    (HERE/'live_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    resume=json.loads((HERE/'resumed.json').read_text())
    resume.update(status=result['status'],verified_at=result['at'],
                  live_workers=len(live),verified_new_request_tasks=len(seen))
    (HERE/'resumed.json').write_text(json.dumps(resume,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('requests','workers')}))


if __name__=='__main__':main()
