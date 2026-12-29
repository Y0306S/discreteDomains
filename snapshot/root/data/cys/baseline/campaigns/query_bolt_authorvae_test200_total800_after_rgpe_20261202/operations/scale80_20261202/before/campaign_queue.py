"""Finite full-test BOLT queue: no SQL until all pinned RGPE results are complete."""
import argparse
import concurrent.futures
import math
import pickle
import sqlite3
import sys
import urllib.request
from pathlib import Path
from common import *

HOSTS = {'LLMOptimizer4': 'cs-fa498-8793f-server', 'LLMOptimizer5': 'cs-123f1-07363-server'}
LEASE_ROOT = BASE/'query_bolt30_lolbo_total800_20261123/services'


def dependency_missing(cfg):
    dep = Path(cfg['queue_dependency']['root'])
    return [t for t in cfg['tasks'] if not (dep/'runs'/t/'complete.json').exists()]


def validate_dependency(cfg):
    """Filesystem-only gate. It must never connect to SQL or inference services."""
    dep = Path(cfg['queue_dependency']['root'])
    assert sha(dep/'recipe.json') == cfg['queue_dependency']['recipe_sha256']
    assert load(dep/'recipe.json')['tasks'] == cfg['tasks']
    assert not dependency_missing(cfg)
    assert not list((dep/'task_pauses').glob('*.json')), 'RGPE still has task pauses'
    records = {}
    for task in cfg['tasks']:
        p = dep/'runs'/task/'complete.json'
        done = load(p)
        assert done['status'] == 'complete' and done['attempts'] == 751
        assert done['identity']['recipe_sha256'] == cfg['queue_dependency']['recipe_sha256']
        assert done['identity']['task'] == task
        assert len(done['rows']) == 800 and len(done['rounds']) == 76
        assert math.isfinite(done['best_runtime']) and done['best_runtime'] > 0
        records[task] = sha(p)
    return dict(dependency_root=str(dep), recipe_sha256=cfg['queue_dependency']['recipe_sha256'],
                completed_tasks=200, completion_sha256=records, passed=True)


def require_gate(cfg, host):
    proof = load(ROOT/'hosts'/host/'dependency_verified.json', {})
    assert proof.get('passed') and proof['completed_tasks'] == 200
    assert proof['recipe_sha256'] == cfg['queue_dependency']['recipe_sha256']
    assert not dependency_missing(cfg), 'RGPE dependency is incomplete'


def database(spec, full=False):
    import psycopg2
    with psycopg2.connect(host='127.0.0.1', port=spec['db_port'], dbname='imdb', user='imdb', password='imdb',
                         connect_timeout=5, options='-c statement_timeout=20000') as conn:
        with conn.cursor() as q:
            q.execute('SHOW data_directory'); assert Path(q.fetchone()[0]).resolve() == Path(spec['pgdata']).resolve()
            q.execute("SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND pid<>pg_backend_pid()")
            assert q.fetchone()[0] == 0, 'Database is still in use'
            q.execute("LOAD 'pg_hint_plan'")
            settings = {}
            for name in ['shared_buffers','work_mem','max_parallel_workers_per_gather','dynamic_shared_memory_type','temp_file_limit']:
                q.execute('SHOW '+name); settings[name] = q.fetchone()[0]
            assert settings == dict(shared_buffers='1GB', work_mem='64MB', max_parallel_workers_per_gather='2',
                                    dynamic_shared_memory_type='sysv', temp_file_limit='8GB'), settings
            counts = {}
            if full:
                for table, expected in [('title',2528312),('movie_info',14835720)]:
                    q.execute('SELECT count(*) FROM '+table); counts[table] = q.fetchone()[0]
                    assert counts[table] == expected
            return dict(spec=spec, settings=settings, table_counts=counts)


def audit(task):
    path = ROOT/'runs'/task/'runtime.sqlite'
    if path.exists():
        with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True, timeout=10) as db:
            for key, raw in db.execute("SELECT key,value FROM kv WHERE key LIKE 'measurement/%'"):
                assert pickle.loads(raw)['status'] in ['complete','safe_failed'], ('Ambiguous SQL',task,key)


def health(cfg):
    def one(w):
        with urllib.request.urlopen(w['url']+'/health', timeout=30) as response:
            h = json.load(response)
        assert h['checkpoint_sha256'] == cfg['vae_sha256']
        return dict(url=w['url'], checkpoint_sha256=h['checkpoint_sha256'])
    with concurrent.futures.ThreadPoolExecutor(24) as pool:
        return list(pool.map(one, load(cfg['vae_pool'])['workers']))


def worker(host, slot):
    assert socket.gethostname() == HOSTS[host]
    cfg = verify(); require_gate(cfg, host)
    spec = next(s for s in cfg['workers'] if s['host']==host and s['slot']==slot)
    state_path = ROOT/'hosts'/host/f'worker{slot}.json'
    with lock(ROOT/'locks'/f'worker{slot}.lock'), lock(LEASE_ROOT/f'slot{slot}.lock'):
        ready = database(spec, full=True)
        atomic(ROOT/'hosts'/host/f'database{slot}.json', ready)
        for task in cfg['tasks']:
            if (ROOT/'PAUSE').exists() or (ROOT/'STOP').exists():
                break
            folder = ROOT/'runs'/task
            if (folder/'complete.json').exists() or (ROOT/'task_pauses'/(task+'.json')).exists():
                continue
            try:
                own = lock(folder/'task.lock')
            except BlockingIOError:
                continue
            try:
                if (folder/'complete.json').exists():
                    continue
                audit(task); database(spec)
                with (ROOT/'logs'/(task+'.log')).open('ab',buffering=0) as log:
                    child = subprocess.Popen(['taskset','-c',str(spec['optimizer_cpu']),PYTHON,'-u',str(ROOT/'task.py'),task],
                        env=environment(spec), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    atomic(state_path,dict(host=host,slot=slot,status='running',task=task,pid=child.pid,
                        start_ticks=ticks(child.pid),database_port=spec['db_port']))
                    code = child.wait()
                if not (folder/'complete.json').exists() and not (ROOT/'PAUSE').exists():
                    atomic(ROOT/'task_pauses'/(task+'.json'),dict(task=task,host=host,slot=slot,exit_code=code,
                        reason='Task stopped; audit journal before retry'))
                    if len(list((ROOT/'task_pauses').glob('*.json'))) >= 2:
                        (ROOT/'PAUSE').touch()
                        break
                    database(spec, full=True)
            finally:
                own.close()
        atomic(state_path,dict(host=host,slot=slot,status='idle'))


def summarize(cfg):
    hosts = [load(ROOT/'hosts'/host/'status.json',{}) for host in HOSTS]
    current = [h for h in hosts if time.time()-h.get('at',0)<90]
    done = sum((ROOT/'runs'/t/'complete.json').exists() for t in cfg['tasks'])
    missing = dependency_missing(cfg)
    atomic(ROOT/'status.json',dict(status='complete' if done==200 else 'queued_after_rgpe' if missing else 'paused' if (ROOT/'PAUSE').exists() else 'starting_or_running',
        completed_tasks=done,total_tasks=200,new_evaluations=sum(load(ROOT/'runs'/t/'progress.json',{}).get('attempts',0) for t in cfg['tasks']),
        total_new_evaluations=154000,dependency_completed_tasks=200-len(missing),dependency_total_tasks=200,
        actual_live_workers=sum(h.get('live_task_children',0) for h in current),worker_capacity=48,hosts=hosts,
        paused_tasks=[p.stem for p in (ROOT/'task_pauses').glob('*.json')],fresh_campaign=True,reuse_prior_test20_results=False))


def supervise(host):
    assert socket.gethostname() == HOSTS[host]
    cfg = verify()
    with lock(ROOT/'locks'/f'supervisor_{host}.lock'):
        atomic(ROOT/'hosts'/host/'process.json',dict(host=host,pid=os.getpid(),start_ticks=ticks(os.getpid())))
        while not (ROOT/'STOP').exists():
            missing = dependency_missing(cfg)
            if not missing:
                try:
                    proof = validate_dependency(cfg)
                    atomic(ROOT/'hosts'/host/'dependency_verified.json',proof)
                    checked = health(cfg)
                    atomic(ROOT/'hosts'/host/'vae_health.json',dict(services=checked,healthy=24))
                    break
                except Exception as exc:
                    atomic(ROOT/'hosts'/host/'status.json',dict(host=host,status='waiting_for_dependency_validation_or_vae',error=repr(exc),live_task_children=0))
            else:
                atomic(ROOT/'hosts'/host/'status.json',dict(host=host,status='queued_after_rgpe',dependency_completed_tasks=200-len(missing),
                    dependency_total_tasks=200,live_task_children=0,new_experiment_SQL_calls=0))
            if host=='LLMOptimizer4':
                summarize(cfg)
            time.sleep(60)
        if (ROOT/'STOP').exists():
            return
        specs = [s for s in cfg['workers'] if s['host']==host]
        records = {}
        while not (ROOT/'STOP').exists():
            mem = resources(); headroom = (mem['memory_limit']-mem['memory_bytes'])/2**30
            admitted_now = 0
            for s in specs:
                i=s['slot']
                if i in records or (ROOT/'PAUSE').exists():
                    continue
                if admitted_now>=4 or headroom<16:
                    break
                path=ROOT/'hosts'/host/f'supervisor_worker{i}.json';saved=load(path,{})
                if alive(saved):
                    records[i]=saved;continue
                # Do not launch into a DB still leased by a draining RGPE/old-author worker.
                try:
                    test=lock(LEASE_ROOT/f'slot{i}.lock');test.close()
                except BlockingIOError:
                    continue
                with (ROOT/'logs'/f'worker{i}.log').open('ab',buffering=0) as log:
                    child=subprocess.Popen([PYTHON,'-u',str(ROOT/'campaign_queue.py'),'worker','--host',host,'--slot',str(i)],
                        env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                records[i]=dict(host=host,pid=child.pid,start_ticks=ticks(child.pid))
                atomic(path,records[i]);admitted_now+=1
            states=[load(ROOT/'hosts'/host/f"worker{s['slot']}.json",{}) for s in specs]
            actual=sum(alive(s) for s in states if s.get('status')=='running')
            live=sum(alive(r) for r in records.values())
            atomic(ROOT/'hosts'/host/'status.json',dict(host=host,status='running' if live or len(records)<24 else 'finished',
                live_task_children=actual,live_worker_supervisors=live,admitted_workers=len(records),worker_capacity=24,
                workers=states,memory_headroom_GiB=headroom,memory_events=mem['memory_events']))
            if host=='LLMOptimizer4':
                summarize(cfg)
            if all((ROOT/'runs'/t/'complete.json').exists() for t in cfg['tasks']):
                if host=='LLMOptimizer4':
                    with (ROOT/'logs/report.log').open('ab') as log:
                        try:
                            result=subprocess.run([PYTHON,str(ROOT/'compare.py')],env=environment(),stdout=log,stderr=subprocess.STDOUT,timeout=600)
                            atomic(ROOT/'reports/report_health.json',dict(returncode=result.returncode))
                        except subprocess.TimeoutExpired:
                            atomic(ROOT/'reports/report_health.json',dict(status='report_timeout',experiment_complete=True))
                break
            hosts=[load(ROOT/'hosts'/h/'status.json',{}) for h in HOSTS]
            if all(h.get('status')=='finished' for h in hosts):
                break
            time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('role',choices=['supervise','worker']);p.add_argument('--host',required=True,choices=list(HOSTS));p.add_argument('--slot',type=int)
    a=p.parse_args()
    if a.role=='supervise':
        supervise(a.host)
    else:
        worker(a.host,a.slot)
