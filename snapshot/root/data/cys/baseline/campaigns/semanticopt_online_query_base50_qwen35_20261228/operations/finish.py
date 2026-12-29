"""Back up completed tasks, release owned GPU services, and publish the cohort."""
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from common import atomic,load,lock,digest

REPO = 'shansoround/discrete-domains-results'
PREFIX = 'semanticopt-online-query-base50-qwen35-20261228'


def publish(stage, prefix):
    config=load('/root/data/discreteDomains-upload-supervisor/config.json')
    os.environ.update(config['env'])
    os.environ['HF_TOKEN_PATH']='/root/.cache/huggingface/token'
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    logging.disable(logging.CRITICAL)
    sys.path.insert(0,'/root/discreteDomains/migration')
    from upload_tuning import configure_upload_route,verify_json_object
    configure_upload_route()
    import httpx
    from huggingface_hub import HfApi,set_client_factory
    set_client_factory(lambda:httpx.Client(timeout=httpx.Timeout(120,connect=15),follow_redirects=True))
    api=HfApi()
    assert api.whoami()['name']=='shansoround'
    commit=api.upload_folder(repo_id=REPO,repo_type='dataset',folder_path=str(stage),
        path_in_repo=prefix,ignore_patterns=['.cache/**'],
        commit_message='Save completed base-Qwen SemanticOpt query results')
    info=api.repo_info(REPO,repo_type='dataset',revision=commit.oid,files_metadata=True)
    entries={f.rfilename:f for f in info.siblings}
    for p in stage.iterdir():
        if p.is_file(): verify_json_object(entries[prefix+'/'+p.name],p)
    return dict(repo_id=REPO,prefix=prefix,revision=commit.oid,verified=True,
        files={p.name:digest(p) for p in stage.iterdir() if p.is_file()},at=time.time(),
        url=f'https://huggingface.co/datasets/{REPO}/tree/{commit.oid}/{prefix}')


def export_task(task):
    source=ROOT/'query/runs'/task
    state=load(source/'status.json')
    assert state['status']=='complete' and state['evaluations']==750
    assert state['recipe_sha256']==digest(ROOT/'recipe.json')
    stage=ROOT/'publication/tasks'/task
    stage.mkdir(parents=True,exist_ok=True)
    snapshot=stage/'observations.sqlite'
    if not snapshot.exists():
        with sqlite3.connect(f'file:{source}/observations.sqlite?mode=ro',uri=True) as src, sqlite3.connect(snapshot) as dst:
            src.backup(dst)
            assert dst.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    with sqlite3.connect(snapshot) as db:
        rows=[json.loads(v) for (v,) in db.execute('select value from records order by n')]
        initial=json.loads(db.execute("select value from state where key='initial'").fetchone()[0])
        pending=json.loads(db.execute("select value from state where key='pending'").fetchone()[0])
        assert len(rows)==750 and len(initial)==50 and pending is None
        assert len({json.dumps(r['configuration'],sort_keys=True) for r in initial+rows})==800
    atomic(stage/'complete.json',dict(task=task,status='complete',initial=initial,rows=rows,
        total_observations=800,fresh_evaluations=750,batches=75,base_model=load(ROOT/'recipe.json')['query']['base'],
        adapter=None,recipe_sha256=digest(ROOT/'recipe.json'),at=time.time()))
    shutil.copy2(source/'status.json',stage/'status.json')
    return stage


def release_gpus():
    stopped=[]
    for name in [f'replica{i:02}' for i in range(12)]+['broker']:
        p=ROOT/'processes'/(name+'.json')
        if not p.exists():continue
        record=load(p)
        proc=Path('/proc')/str(record['pid'])
        try:
            ticks=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]
            cmd=proc.joinpath('cmdline').read_bytes()
            if ticks==record['start_ticks'] and str(ROOT/'services/qwen_inference_server.py').encode() in cmd:
                os.kill(record['pid'],signal.SIGTERM);stopped.append(record)
        except FileNotFoundError:pass
    atomic(ROOT/'operations/gpu_release.json',dict(processes=stopped,at=time.time()))


def main():
    with lock(ROOT/'locks/finish.lock'):
        recipe=load(ROOT/'recipe.json')
        while True:
            done=[];errors=[]
            states=[]
            for task in recipe['query']['test']:
                f=ROOT/'query/runs'/task/'status.json'
                states.append(load(f) if f.exists() else dict(task=task,status='queued',evaluations=0))
            complete_count=sum(s.get('status')=='complete' for s in states)
            atomic(ROOT/'status.json',dict(status='complete' if complete_count==50 else 'running',
                completed_tasks=complete_count,total_tasks=50,
                fresh_evaluations=sum(s.get('evaluations',0) for s in states),fresh_target=37500,
                cached_initial_observations=2500,at=time.time(),
                failures=[t for t in recipe['query']['test'] if (ROOT/'query/runs'/t/'failure.json').exists()],
                tasks=states))
            if complete_count==50 and not (ROOT/'operations/gpu_release.json').exists():
                release_gpus()
            for task in recipe['query']['test']:
                status=ROOT/'query/runs'/task/'status.json'
                if not status.exists() or load(status).get('status')!='complete':continue
                done.append(task)
                receipt=ROOT/'publication/receipts'/(task+'.json')
                if receipt.exists() and load(receipt).get('verified'):continue
                try:
                    stage=export_task(task)
                    atomic(receipt,publish(stage,PREFIX+'/tasks/'+task))
                except Exception as exc:
                    errors.append(dict(task=task,error_type=type(exc).__name__,at=time.time()))
            # Release models as soon as evaluation ends, regardless of upload availability.
            if len(done)==50 and not (ROOT/'operations/gpu_release.json').exists():
                release_gpus()
            atomic(ROOT/'publication/status.json',dict(completed_tasks=len(done),tasks=50,
                verified_task_uploads=len(list((ROOT/'publication/receipts').glob('*.json'))),
                errors=errors,at=time.time()))
            if len(done)==50 and not errors:
                stage=ROOT/'publication/cohort';stage.mkdir(parents=True,exist_ok=True)
                with tarfile.open(stage/'reproducibility.tar.gz','w:gz',compresslevel=3) as archive:
                    for folder in ['code','services','operations','initializations']:
                        for p in (ROOT/folder).glob('*'):
                            if p.is_file() and p.suffix in ('.py','.json'):
                                archive.add(p,arcname=str(p.relative_to(ROOT)))
                    for name in ['recipe.json','identity.json','allocation.json','README.md']:
                        archive.add(ROOT/name,arcname=name)
                atomic(stage/'summary.json',dict(status='complete',tasks=50,total_observations=40000,
                    fresh_evaluations=37500,training_started=False,base_model=recipe['query']['base'],
                    adapter=None,task_receipts={p.stem:load(p) for p in (ROOT/'publication/receipts').glob('*.json')}))
                try:
                    receipt=publish(stage,PREFIX+'/cohort1')
                    atomic(ROOT/'COMPLETE_AND_BACKED_UP.json',receipt)
                    atomic(ROOT/'READY_FOR_CUMULATIVE_TRAINING.json',dict(completed_tasks=50,
                        next_tasks=recipe['registered_cohorts'][1],training_started=False,
                        review_boundary=True,at=time.time()))
                    return
                except Exception as exc:
                    atomic(ROOT/'publication/cohort_error.json',dict(error_type=type(exc).__name__,at=time.time()))
            time.sleep(30)


if __name__=='__main__':main()
