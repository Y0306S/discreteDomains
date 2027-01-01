"""Initialize private runtime files and freeze checked experiment inputs.

Run init, then tests and all model/SQL preflights, then freeze. Never unfreeze
an experiment that has observations; create a new campaign for changed inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'code')]
from query_protocol import atomic,digest


def initialize():
    for name in ['services','logs','tasks','evidence']:
        (ROOT/name).mkdir(exist_ok=True)
    token=ROOT/'services/token'
    if not token.exists():
        with os.fdopen(os.open(token,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
            f.write(secrets.token_urlsafe(48)+'\n')
    token.chmod(0o600)
    deps=ROOT/'query_deps'
    original=Path('/root/data/cys/baseline/campaigns/query_our_orpo_rl800_20261112/query_deps')
    if not deps.exists():
        if not original.is_dir():raise FileNotFoundError('Restore source dependency directory: '+str(original))
        deps.symlink_to(original,target_is_directory=True)
    pool=ROOT/'services/vae_pool.json'
    expected=dict(domain='ceb_query_runtime',token_file=str(token),
        workers=[dict(url='http://127.0.0.1:'+str(p)) for p in [22120,22121]],
        checkpoint_sha256='83a4942701bffaaf8311887e530e3157b6843134e52e9f53d59f957c24aebab1')
    if pool.exists():assert json.loads(pool.read_text())==expected,'Unexpected VAE pool'
    else:atomic(pool,expected)
    print('Private token and runtime directories ready; no workers started.')


def freeze():
    target=ROOT/'services/recipe_frozen.json'
    if target.exists():
        from run import verify
        verify();print('Existing frozen inputs verified.');return
    if any((ROOT/'tasks').glob('*/warm.sqlite')):
        raise RuntimeError('Refusing to freeze a changed experiment with observations')
    recipe=json.loads((ROOT/'recipe.json').read_text())
    fsbo=json.loads((ROOT/'fsbo_recipe.json').read_text())
    allocation=json.loads((ROOT/'allocation.json').read_text())
    evidence=[ROOT/'evidence'/name for name in ['tests.json','model_canary.json']]
    for host,data in allocation['hosts'].items():
        evidence.append(ROOT/'evidence'/f'{host}.oracle_canary.json')
        evidence.extend(ROOT/'evidence'/f'{host}.slot{i:02}.json' for i in range(len(data['slots'])))
    for p in evidence:
        data=json.loads(p.read_text())
        if 'slot' not in p.name:assert data['passed'],str(p)
    weights=json.loads((ROOT/'evidence/base_weight_files.json').read_text())
    actual=sorted(p.name for p in Path(weights['base']).glob('*.safetensors'))
    assert actual==sorted(weights['shards']), 'Missing or additional base weights'
    assert len(recipe['tasks'])==len(set(recipe['tasks']))==100
    assert recipe['tasks'][:20]==recipe['missing_priority_tasks']
    files={}
    for name in ['recipe.json','fsbo_recipe.json','batch_policy.json','allocation.json','deployment.json','services/vae_pool.json','evidence/base_weight_files.json']:
        p=ROOT/name;files[str(p)]=digest(p)
    for p in (ROOT/'assets').glob('*.json'):files[str(p)]=digest(p)
    for directory in ['code','operations']:
        for p in (ROOT/directory).glob('*.py'):
            if p.name=='prepare_databases.py':continue
            files[str(p)]=digest(p)
    # Weights and source dependencies are checked here, outside timed tasks.
    for path,expected in fsbo['pinned_files'].items():
        if digest(path)!=expected:raise ValueError('External FSBO input differs: '+path)
        # VAE and FSBO weights are modest; retain their checks at worker startup.
        files[path]=expected
    for p in evidence:files[str(p)]=digest(p)
    for p in sorted((ROOT/'query_deps').rglob('*.py')):files[str(p)]=digest(p)
    # Pin the SQL workloads and native codec implementation as well.
    for directory in [Path(fsbo['native'])/'workload',Path(fsbo['native'])/'codec']:
        for p in directory.rglob('*'):
            if p.suffix=='.py':files[str(p)]=digest(p)
    from query_data import definition
    for task in recipe['tasks']+['CEB_10A19']:
        p=definition(task)[3];files[str(p)]=digest(p)
    atomic(target,dict(format='query-stock-recovery-inputs-v1',files=files,at=time.time()))
    print('Frozen',len(files),'inputs. Runtime credentials are excluded.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['init','freeze'])
    if p.parse_args().command=='init':initialize()
    else:freeze()
