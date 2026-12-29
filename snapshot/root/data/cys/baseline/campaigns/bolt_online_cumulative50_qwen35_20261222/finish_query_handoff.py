#!/usr/bin/env python3
"""Finite query completion gate: validate, drain generation, back up to HF, hand off.

Runs once. It never starts CPU experiments or changes unrelated GPU services.
"""
import collections
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import time

from online_common import ROOT, STATIC_QUERY, atomic, cohort, generation_dir, sha
from generate_online import validate

OPS=ROOT/'parallel_generation_20261223'
OUT=ROOT/'query_handoff_20261223'
REPO='shansoround/discrete-domains-results'
PREFIX='bolt-online-qwen35-cohort2-query-warm50-20261223'
SECRET=re.compile(rb'(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)')


def state(stage,**kw):
    atomic(OUT/'status.json',dict(stage=stage,pid=os.getpid(),at=time.time(),**kw))
    print(json.dumps(dict(stage=stage,at=time.time(),**kw)),flush=True)


def owned_workers():
    result=[]
    for f in (OPS/'workers').glob('*.json'):
        value=json.loads(f.read_text());pid=value['pid']
        try:cmd=(Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0',b' ').decode()
        except OSError:continue
        if str(ROOT/'generate_parallel.py') in cmd:
            result.append(value)
    return result


def copy_checked(source,destination):
    destination.parent.mkdir(parents=True,exist_ok=True)
    blob=source.read_bytes()
    if SECRET.search(blob):raise ValueError('Credential-shaped value in export: '+source.name)
    destination.write_bytes(blob)


def snapshot_domain(domain,dest):
    folder=generation_dir(domain)
    copy_checked(folder/'identity.json',dest/'identity.json')
    for task in cohort(domain):
        for suffix in ['.json','.random_fallback.json','.failed.json']:
            source=folder/(task+suffix)
            if source.exists():copy_checked(source,dest/source.name)
        source=folder/(task+'.sqlite')
        if source.exists():
            with sqlite3.connect(source.as_uri()+'?mode=ro',uri=True) as src,sqlite3.connect(dest/source.name) as dst:
                src.backup(dst)
                assert dst.execute('PRAGMA quick_check').fetchone()[0]=='ok'
                for row in dst.execute('SELECT text,accepted,error FROM samples'):
                    if any(SECRET.search(v.encode()) for v in row if v):
                        raise ValueError('Credential-shaped value in generation journal')


def export_results():
    results=OUT/'results';results.mkdir(exist_ok=True)
    identity=json.loads((generation_dir('query')/'identity.json').read_text())
    manifest=json.loads((OPS/'manifest.json').read_text())
    cfg=json.loads((STATIC_QUERY/'recipe.json').read_text())
    original=json.loads(Path(cfg['pool_path']).read_text())['tasks']
    sys.path.insert(0,'/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
    from query_data import plan_key,canonicalize
    assert sha(Path(cfg['pool_path']))==cfg['pool_sha256']
    pools={};additional={};audit=[]
    for task in cohort('query'):
        path=generation_dir('query')/(task+'.json');v=json.loads(path.read_text())
        assert v['task']==task and len(v['items'])==20 and v['evaluated'] is False
        ident=v['identity']
        assert ident['model']==identity['model'] and ident['weights_sha256']==identity['weights_sha256']
        assert ident['cohort']==2 and ident['domain']=='query'
        if ident != identity:
            assert ident['amendment_sha256']==sha(OPS/'manifest.json')
        seen=set();rows=[]
        for row in original[task]:
            plan=canonicalize(task,row['plan'],strict=True);key=plan_key(plan)
            assert key not in seen;seen.add(key)
            rows.append(dict(row,initialization_source='shared_original30'))
        assert len(rows)==30
        sources=collections.Counter()
        for row in v['items']:
            _,key=validate('query',task,json.dumps({'plan':row['plan']}))
            assert key not in seen;seen.add(key)
            source=row.get('source','trained_warm_start_model')
            assert source in ['trained_warm_start_model','random_valid_fallback']
            sources[source]+=1
            rows.append(dict(row,source=source,initialization_source=source,validated=True,evaluated=False,cross_join=False))
        assert len(rows)==len(seen)==50
        pools[task]=rows
        additional[task]=rows[30:]
        audit.append(dict(task=task,unique_plans=50,shared_original=30,
            additional_model=sources['trained_warm_start_model'],additional_random=sources['random_valid_fallback'],
            historical_generation_samples=v['samples'],task_output_sha256=sha(path)))
    atomic(results/'query_warm50_pool.json',dict(schema_version=1,domain='query',cohort=2,
        tasks=pools,initializations_per_task=50,additional_starts_scored=False,
        current_stage='warm_start_generation_complete',BOLT_evaluations_complete=False))
    atomic(results/'query_additional20_pool.json',dict(tasks=additional,generation_only=True,
        evaluated=False,sql_evaluations=0,original_warm30_pool_sha256=cfg['pool_sha256'],
        model=identity['model'],weights_sha256=identity['weights_sha256'],cohort=2))
    copy_checked(Path(cfg['pool_path']),results/'shared_original30_pool.json')
    summary=dict(stage='query_warm_start_generation_complete',domain='query',cohort=2,
        tasks_complete=50,tasks_total=50,plans_per_task=50,total_distinct_plans=2500,
        shared_original_plans=1500,additional_model_plans=sum(r['additional_model'] for r in audit),
        additional_random_plans=sum(r['additional_random'] for r in audit),
        all_50_task_pools_revalidated=True,optimization_started=False,additional_starts_scored=False,
        model=identity['model'],weights_sha256=identity['weights_sha256'],at=time.time())
    atomic(results/'query_summary.json',summary);atomic(results/'query_validation.json',dict(tasks=audit))
    snapshot_domain('query',results/'query_generation')
    snapshot_domain('peptide',results/'peptide_paused_generation')
    completed_peptide=[t for t in cohort('peptide') if (generation_dir('peptide')/(t+'.json')).exists()]
    atomic(results/'peptide_pause.json',dict(status='paused_for_query_first',completed_pools=completed_peptide,
        complete=len(completed_peptide),total=50,partial_journals_preserved=True,at=time.time()))
    for name in ['task_order.json','generate_online.py','generate_parallel.py','supervise_parallel.py',
                 'online_common.py','online_prompts.py','finish_query_handoff.py']:
        copy_checked(ROOT/name,results/'code'/name)
    for name in ['manifest.json','launch_verification.json','README.md']:
        copy_checked(OPS/name,results/'generation_policy'/name)
    files=[]
    for f in sorted(results.rglob('*')):
        if f.is_file():files.append(dict(path=str(f.relative_to(results)),bytes=f.stat().st_size,sha256=sha(f)))
    atomic(results/'file_manifest.json',dict(files=files,at=time.time(),consistency='All BOLT generation workers exited before snapshots; each SQLite backup quick_check passed.'))
    archive=OUT/'query50_and_peptide_pause.tar.gz'
    temp=archive.with_suffix('.partial')
    with tarfile.open(temp,'w:gz',compresslevel=3) as tar:
        tar.add(results,arcname='results')
    os.replace(temp,archive)
    stage=OUT/'hf';stage.mkdir(exist_ok=True)
    shutil.copy2(archive,stage/archive.name)
    for name in ['query_summary.json','query_validation.json','query_warm50_pool.json',
                 'query_additional20_pool.json','peptide_pause.json','file_manifest.json']:
        shutil.copy2(results/name,stage/name)
    atomic(stage/'publication_manifest.json',dict(repo_id=REPO,prefix=PREFIX,
        files=[dict(path=f.name,bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(stage.iterdir()) if f.is_file() and f.name!='publication_manifest.json'],
        model_weights_included=False,model_weight_hash_recorded=True,at=time.time()))
    (stage/'README.md').write_text('''# Online BOLT Qwen3.5: cohort 2 query warm starts\n\n50/50 query task pools validated. Each task has the original 30 shared plans plus\n20 additional distinct valid connected plans, for 50 starts and 2,500 plans total.\nAdditional starts record model or random-valid provenance. The new policy caps\nmodel attempts at 200, preserves pre-amendment histories, then fills distinct\nrandom valid plans. Historical attempt counts remain explicit.\n\nThis is generation completion, not SQL scoring or BOLT optimization completion.\nThe additional 20 plans per task still require scoring before optimization.\nThe query round1 model is the verified five-epoch Qwen3.5-9B domain checkpoint;\nits identity and weight hash are included. Model weights are not in this results export.\n\nThe archive preserves all query raw generation journals, source code, exact\nshared30 records, validation and policy manifests, and the paused peptide partial\njournals/completed pools. Every SQLite snapshot passed quick_check. Peptide\nremains incomplete and paused for query-first CPU experiments.\n''')
    return stage,summary


def publish(stage):
    cfg=json.loads(Path('/root/data/discreteDomains-upload-supervisor/config.json').read_text())
    os.environ.update(cfg['env']);os.environ['HF_TOKEN_PATH']='/root/.cache/huggingface/token'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    logging.disable(logging.CRITICAL)
    sys.path.insert(0,'/root/discreteDomains/migration')
    from upload_tuning import configure_upload_route,verify_json_object
    configure_upload_route()
    import httpx
    from huggingface_hub import HfApi,set_client_factory
    set_client_factory(lambda:httpx.Client(timeout=httpx.Timeout(120,connect=15),follow_redirects=True))
    api=HfApi();assert api.whoami()['name']=='shansoround'
    assert api.repo_info(REPO,repo_type='dataset').id==REPO
    commit=api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(stage),
        path_in_repo=PREFIX,ignore_patterns=['.cache/**'],
        commit_message='Save completed online BOLT cohort2 query warm50 and paused peptide generation')
    remote=api.repo_info(REPO,repo_type='dataset',revision=commit.oid,files_metadata=True)
    entries={f.rfilename:f for f in remote.siblings}
    for f in stage.iterdir():
        if f.is_file():verify_json_object(entries[PREFIX+'/'+f.name],f)
    receipt=dict(repo_id=REPO,prefix=PREFIX,revision=commit.oid,verified=True,at=time.time(),
        url=f'https://huggingface.co/datasets/{REPO}/tree/{commit.oid}/{PREFIX}',
        files={f.name:sha(f) for f in stage.iterdir() if f.is_file()})
    atomic(OUT/'hf_publication.json',receipt)
    return receipt


def main():
    OUT.mkdir(exist_ok=True)
    lock=(OUT/'handoff.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'READY_FOR_CPU.json').exists():
        state('already_ready_for_cpu');return
    while True:
        missing=[t for t in cohort('query') if not (generation_dir('query')/(t+'.json')).exists()]
        if not missing:break
        state('waiting_for_query_completion',query_complete=50-len(missing),missing=missing)
        if not any(w.get('domain')=='query' for w in owned_workers()):
            raise RuntimeError('Query incomplete and no live query generator; do not claim completion')
        time.sleep(15)
    # A coarse structural check prevents stopping peers for an invalid completion marker.
    for task in cohort('query'):
        result=json.loads((generation_dir('query')/(task+'.json')).read_text())
        assert result['task']==task and len(result['items'])==20
    (OPS/'STOP').write_text('User requested query-first CPU handoff after50/50 query generation; preserve peptide journals.\n')
    while owned_workers():
        state('draining_generation_workers',remaining=len(owned_workers()))
        time.sleep(5)
    state('validating_and_exporting')
    stage,summary=export_results()
    for attempt in range(1,4):
        try:
            state('uploading_to_huggingface',attempt=attempt,repo=REPO,prefix=PREFIX)
            receipt=publish(stage);break
        except Exception as exc:
            state('upload_retry',attempt=attempt,error_type=type(exc).__name__)
            if attempt==3:raise
            time.sleep(15)
    ready=dict(status='ready_for_user_cpu_switch',query_tasks_complete=50,
        query_plans_per_task=50,huggingface=receipt,peptide='paused_with_journals_preserved',
        BOLT_generation_workers_running=len(owned_workers()),cpu_experiments_started=False,
        next_action='User switches to CPU; prepare scoring and BOLT evaluation for these50 query tasks.',at=time.time())
    atomic(OUT/'READY_FOR_CPU.json',ready)
    queue=Path('/root/reports/bolt_online50_plan_20261222/QUEUE.json');q=json.loads(queue.read_text())
    q.update(status='query_generation_backed_up_waiting_for_cpu_switch',updated_at=time.time())
    q['cohort2'].update(status='query_generation_complete_peptide_paused',query_handoff=str(OUT/'READY_FOR_CPU.json'),evaluation_started=False)
    q['hardware_handoff_policy'].update(after_generation='Query-first: pause peptide, verify queryHF publication, wait for CPU switch.',
        huggingface_backup_required_after_every_completed_stage=True)
    atomic(queue,q)
    state('ready_for_cpu_switch',query_complete=50,repo=REPO,revision=receipt['revision'],url=receipt['url'])

if __name__=='__main__':
    try:main()
    except Exception as exc:
        atomic(OUT/'error.json',dict(error_type=type(exc).__name__,at=time.time()))
        state('failed',error_type=type(exc).__name__)
        raise SystemExit(1)
