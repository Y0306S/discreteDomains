"""Install the user-requested prompt amendment only after cooperative worker drain.

Leaves STOP in place for explicit post-install verification and supervisor restart.
Does not rewrite observation journals, saved requests, recipe or model weights.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'code'))
from common import atomic, digest, load, lock, verify


def main():
    assert (ROOT/'STOP').exists(), 'Cooperative drain must be requested first'
    assert not (HERE/'installed.json').exists(), 'Already installed; inspect receipt'
    recipe=verify()
    checked=load(HERE/'envelope_check.json')
    assert checked['tasks']==50 and checked['initial_plans_checked']==2500
    with ExitStack() as guards:
        for task in recipe['query']['test']:
            guards.enter_context(lock(ROOT/'locks'/(task+'.claim')))
            folder=ROOT/'query/runs'/task
            if folder.exists():guards.enter_context(lock(folder/'task.lock'))
        # All evaluators have returned; the parent claims also had to be released.
        boundary=[]
        for task in recipe['query']['test']:
            folder=ROOT/'query/runs'/task
            path=folder/'observations.sqlite'
            if not path.exists():
                boundary.append(dict(task=task,records=0,journal=False));continue
            with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
                rows=db.execute('SELECT n,value FROM records ORDER BY n').fetchall()
                state=dict(db.execute('SELECT key,value FROM state'))
            pending=json.loads(state.get('pending','null'))
            failure=(folder/'failure.json').exists()
            if pending and pending.get('status')=='in_flight':
                assert failure, f'Unresolved SQL in {task} must remain isolated for review'
            boundary.append(dict(task=task,records=len(rows),journal=True,
                pending_status=pending.get('status') if pending else None,
                isolated_failure=failure,
                records_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                state_sha256=hashlib.sha256(json.dumps(sorted(state.items())).encode()).hexdigest(),
                saved_proposal_batch_sha256=hashlib.sha256(state['proposal_batch'].encode()).hexdigest()
                    if 'proposal_batch' in state else None,
                status=load(folder/'status.json') if (folder/'status.json').exists() else None))
        identity=load(ROOT/'identity.json')
        assert digest(ROOT/'identity.json')==digest(HERE/'original/identity.json')
        changes=[]
        for name in ('batch.py','query_prompt_rules.py'):
            source=HERE/name;destination=ROOT/'code'/name
            old=digest(destination) if destination.exists() else None
            shutil.copyfile(source,destination.with_suffix('.py.tmp'))
            destination.with_suffix('.py.tmp').replace(destination)
            identity['files'][str(destination)]=digest(destination)
            changes.append(dict(path=str(destination),old_sha256=old,new_sha256=digest(destination)))
        policy=dict(version=checked['policy'],policy_sha256=checked['policy_sha256'],
            parent_identity_sha256=digest(HERE/'original/identity.json'),
            recipe_sha256=digest(ROOT/'recipe.json'),at=time.time(),changes=changes,
            boundary=boundary,
            activation='Newly constructed requests only; saved requests/batches replay unchanged',
            retry_prompt_reuse_unchanged=True,validator_unchanged=True,
            inference_and_oracle_settings_unchanged=True)
        atomic(HERE/'policy.json',policy)
        # The existing final exporter includes top-level operations metadata.
        published_policy=ROOT/'operations/query_prompt_policy_v2.json'
        atomic(published_policy,policy)
        identity['files'][str(published_policy)]=digest(published_policy)
        identity.setdefault('amendments',[]).append(dict(
            kind='explicit_query_prompt_rules',policy=str(published_policy),
            policy_sha256=checked['policy_sha256'],at=policy['at']))
        atomic(ROOT/'identity.json',identity)
        verify()
        atomic(HERE/'installed.json',dict(at=time.time(),identity_sha256=digest(ROOT/'identity.json'),
            policy_sha256=checked['policy_sha256'],tasks=len(boundary),
            total_existing_records=sum(t['records'] for t in boundary),STOP_retained=True))
        print(json.dumps(load(HERE/'installed.json')))


if __name__=='__main__':main()
