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

HOSTS = {'LLMOptimizer4': 'cs-fa498-8793f-server', 'LLMOptimizer5': 'cs-123f1-07363-server',
         'Controller': 'cs-94bac-0693e-server'}
LEASE_ROOT = BASE/'query_bolt30_lolbo_total800_20261123/services'
SCALE = ROOT/'operations/scale80_20261202'


def scale_policy(host=None):
    policy = load(SCALE/'allocation.json')
    overrides = load(ROOT/'operations/warm50_launch_20261203/deployment.json', {})
    policy.update(overrides.get('host_policy', {}).get(host, {}))
    return policy


def host_capacity(cfg, host):
    return sum(s['host'] == host for s in cfg['workers'])


def admission_allowed(policy, admitted, cpu_cores, headroom, cpu_pressure, io_pressure):
    if headroom < policy['minimum_memory_headroom_GiB']:
        return False
    if admitted < policy['initial_workers_per_host']:
        return True
    return (headroom >= policy['additional_memory_headroom_GiB']
            and cpu_cores < policy['additional_cpu_limit']
            and cpu_pressure < policy['additional_cpu_pressure_limit']
            and io_pressure < policy['additional_io_pressure_limit'])


def pressure(resource):
    data = Path('/sys/fs/cgroup', resource+'.pressure').read_text()
    return float(dict(item.split('=') for item in data.splitlines()[0].split()[1:])['avg10'])/100


def place_database(spec):
    """Called only under the DB lease, after dependency validation and idle checks."""
    pid = int((Path(spec['pgdata'])/'postmaster.pid').read_text().splitlines()[0])
    command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert command[0].endswith(b'/postgres') and str(spec['pgdata']).encode() in command
    lines = subprocess.check_output(['ps','-eo','pid=,ppid='], text=True).splitlines()
    parents = {int(parts[0]):int(parts[1]) for line in lines if len(parts:=line.split())==2}
    family = {pid}
    while True:
        expanded = family | {child for child, parent in parents.items() if parent in family}
        if expanded == family:
            break
        family = expanded
    for child in family:
        try:
            subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups',
                'taskset','-pc',','.join(map(str,spec['postgres_cpus'])),str(child)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except ProcessLookupError:
            pass
        except subprocess.CalledProcessError:
            if Path(f'/proc/{child}').exists():
                raise
    assert os.sched_getaffinity(pid) == set(spec['postgres_cpus'])
    return dict(postmaster_pid=pid, cpus=spec['postgres_cpus'])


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
    assert not (ROOT/'HOLD_FOR_WARM50').exists(), 'Additional20warm-start observations are not ready'
    proof = load(ROOT/'hosts'/host/'dependency_verified.json', {})
    assert proof.get('passed') and proof['completed_tasks'] == 200
    assert proof['recipe_sha256'] == cfg['queue_dependency']['recipe_sha256']
    assert not dependency_missing(cfg), 'RGPE dependency is incomplete'


def database(spec, full=False, place=False):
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
            placement = place_database(spec) if place else None
            counts = {}
            if full:
                for table, expected in [('title',2528312),('movie_info',14835720)]:
                    q.execute('SELECT count(*) FROM '+table); counts[table] = q.fetchone()[0]
                    assert counts[table] == expected
            return dict(spec=spec, settings=settings, table_counts=counts, placement=placement)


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
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        return list(pool.map(one, load(cfg['vae_pool'])['workers']))


def effective_database_spec(spec):
    overrides = load(ROOT/'operations/io_repair_20261203/database_overrides.json', {})
    patch = overrides.get(spec['host']+':'+str(spec['slot']), {})
    assert set(patch) <= {'pgdata','temp_tablespace_dir','ready_receipt'}, 'Only infrastructure paths may change'
    return dict(spec, **patch)


def worker_quarantine(host, slot):
    return ROOT/'worker_pauses'/host/(str(slot)+'.json')


def isolate_worker(host, slot, task, reason, **details):
    record = dict(host=host,slot=slot,task=task,status='quarantined',reason=reason,**details)
    if task:
        atomic(ROOT/'task_pauses'/(task+'.json'),record)
    atomic(worker_quarantine(host,slot),record)
    atomic(ROOT/'hosts'/host/f'worker{slot}.json',record)


def worker(host, slot):
    assert socket.gethostname() == HOSTS[host]
    cfg = verify(); require_gate(cfg, host)
    if worker_quarantine(host,slot).exists():
        return
    spec = effective_database_spec(next(s for s in cfg['workers'] if s['host']==host and s['slot']==slot))
    state_path = ROOT/'hosts'/host/f'worker{slot}.json'
    task = None
    with lock(ROOT/'locks'/f'worker{slot}.lock'), lock(LEASE_ROOT/f'slot{slot}.lock'):
        try:
            ready = database(spec, full=True, place=True)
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
                    if not (folder/'complete.json').exists() and not (ROOT/'PAUSE').exists() and not (ROOT/'STOP').exists():
                        isolate_worker(host,slot,task,'Task process stopped; audit journal and database before retry',exit_code=code)
                        return
                finally:
                    own.close()
        except Exception as exc:
            isolate_worker(host,slot,task,'Worker failed; inspect this worker before retry',error=repr(exc))
            raise
        atomic(state_path,dict(host=host,slot=slot,status='idle'))


def summarize(cfg):
    hosts = [load(ROOT/'hosts'/host/'status.json',{}) for host in HOSTS]
    current = [h for h in hosts if time.time()-h.get('at',0)<90]
    done = sum((ROOT/'runs'/t/'complete.json').exists() for t in cfg['tasks'])
    missing = dependency_missing(cfg)
    atomic(ROOT/'status.json',dict(status='held_for_additional_warm_start_setup' if (ROOT/'HOLD_FOR_WARM50').exists() else 'complete' if done==200 else 'queued_after_rgpe' if missing else 'paused' if (ROOT/'PAUSE').exists() else 'starting_or_running',
        completed_tasks=done,total_tasks=200,new_evaluations=sum(load(ROOT/'runs'/t/'progress.json',{}).get('attempts',0) for t in cfg['tasks']),
        total_new_evaluations=154000, total_new_warm_evaluations=4000, total_bolt_evaluations=150000,
        measured_new_warm_evaluations=sum(load(ROOT/'runs'/t/'progress.json',{}).get('new_warm_evaluations',0) for t in cfg['tasks']),
        measured_bolt_evaluations=sum(load(ROOT/'runs'/t/'progress.json',{}).get('bolt_evaluations',0) for t in cfg['tasks']),
        dependency_completed_tasks=200-len(missing),dependency_total_tasks=200,
        actual_live_workers=sum(h.get('live_task_children',0) for h in current),worker_capacity=len(cfg['workers']),vae_services=len(load(cfg['vae_pool'])['workers']),hosts=hosts,
        paused_tasks=[p.stem for p in (ROOT/'task_pauses').glob('*.json')],
        quarantined_workers=[load(p) for p in (ROOT/'worker_pauses').glob('*/*.json')],
        automatic_campaign_pause_on_worker_failure=False,fresh_campaign=True,reuse_prior_test20_results=False))


def supervise(host):
    assert socket.gethostname() == HOSTS[host]
    cfg = verify()
    with lock(ROOT/'locks'/f'supervisor_{host}.lock'):
        atomic(ROOT/'hosts'/host/'process.json',dict(host=host,pid=os.getpid(),start_ticks=ticks(os.getpid())))
        while not (ROOT/'STOP').exists():
            if (ROOT/'HOLD_FOR_WARM50').exists():
                atomic(ROOT/'hosts'/host/'status.json',dict(host=host,status='held_for_additional_warm_start_setup',
                    live_task_children=0,new_experiment_SQL_calls=0,worker_capacity=host_capacity(cfg,host)))
                if host=='LLMOptimizer4':
                    summarize(cfg)
                time.sleep(60)
                continue
            missing = dependency_missing(cfg)
            if not missing:
                try:
                    proof = validate_dependency(cfg)
                    atomic(ROOT/'hosts'/host/'dependency_verified.json',proof)
                    checked = health(cfg)
                    atomic(ROOT/'hosts'/host/'vae_health.json',dict(services=checked,healthy=len(checked)))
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
        policy = scale_policy(host)
        previous = resources()
        last_additional = 0
        last_base = 0
        observed_cpu = float(Path('/sys/fs/cgroup/cpu.max').read_text().split()[0])/100000
        while not (ROOT/'STOP').exists():
            mem = resources(); headroom = memory_headroom(mem)
            elapsed = mem['at']-previous['at']
            if elapsed >= 10:
                observed_cpu = (mem['cpu_usec']-previous['cpu_usec'])/1e6/elapsed
                previous = mem
            cpu_pressure, io_pressure = pressure('cpu'), pressure('io')
            admitted_now = 0
            for s in specs:
                i=s['slot']
                if i in records or worker_quarantine(host,i).exists() or (ROOT/'PAUSE').exists():
                    continue
                additional = len(records)>=policy['initial_workers_per_host']
                if admitted_now >= (1 if additional else 2):
                    break
                if not admission_allowed(policy, len(records), observed_cpu, headroom, cpu_pressure, io_pressure):
                    break
                if additional and time.time()-last_additional < policy['additional_admission_interval']:
                    break
                if additional and time.time()-last_base < policy['additional_admission_interval']:
                    break
                if i>=52 and not Path(s.get('ready_receipt', str(SCALE/host/f'database_{i}.json'))).exists():
                    continue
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
                if additional:
                    last_additional=time.time()
                else:
                    last_base=time.time()
            states=[load(ROOT/'hosts'/host/f"worker{s['slot']}.json",{}) for s in specs]
            actual=sum(alive(s) for s in states if s.get('status')=='running')
            live=sum(alive(r) for r in records.values())
            atomic(ROOT/'hosts'/host/'status.json',dict(host=host,status='running' if live or len(records)<len(specs) else 'finished',
                live_task_children=actual,live_worker_supervisors=live,admitted_workers=len(records),worker_capacity=len(specs),
                quarantined_slots=[s['slot'] for s in specs if worker_quarantine(host,s['slot']).exists()],
                workers=states,memory_headroom_GiB=headroom,memory_events=mem['memory_events'],observed_cpu_cores=observed_cpu,
                raw_memory_headroom_GiB=(mem['memory_limit']-mem['memory_bytes'])/2**30,
                reclaimable_clean_file_GiB=mem['reclaimable_clean_file_bytes']/2**30,
                cpu_pressure=cpu_pressure,io_pressure=io_pressure,initial_worker_target=policy['initial_workers_per_host'],
                additional_admission_allowed=admission_allowed(policy,len(records),observed_cpu,headroom,cpu_pressure,io_pressure)))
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
