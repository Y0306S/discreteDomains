"""Missing-query recovery with per-task and per-database leases and durable SQL journals."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'query_deps'))
from query_protocol import atomic, digest


def read(name): return json.loads((ROOT/name).read_text())


def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a')
    try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        stream.close()
        raise
    return stream


def verify():
    pins = read('services/recipe_frozen.json')
    for path, expected in pins['files'].items():
        if digest(path) != expected: raise ValueError('Campaign input changed: '+path)
    return read('recipe.json')


def completed(task):
    path = ROOT/'tasks'/task/'complete.json'
    if not path.exists(): return False
    data = json.loads(path.read_text())
    if (data['recipe_sha256'] != digest(ROOT/'recipe.json') or data['task'] != task
            or len(data['rows']) != 800 or data['completed_rounds'] != 80):
        raise ValueError('Completed task identity or budget changed: '+task)
    return True


def lane_for(host, index):
    return read('allocation.json')['hosts'][host]['slots'][index]


def configure(lane):
    os.environ.update(DB_HOST='127.0.0.1', DB_PORT=str(lane['db_port']), DB_NAME='imdb',
                      DB_USER='imdb', DB_PASSWORD='imdb',
                      PGOPTIONS='-c temp_tablespaces='+lane['temp_tablespace_name'])
    os.sched_setaffinity(0, {lane['optimizer_cpu']})


def inspect_lane(lane):
    import psycopg
    with psycopg.connect(host='127.0.0.1', port=lane['db_port'], dbname='imdb',
                         user='imdb', password='imdb', autocommit=True, connect_timeout=5) as c:
        c.execute("LOAD 'pg_hint_plan'")
        active = c.execute("SELECT count(*) FROM pg_stat_activity WHERE state='active' AND pid<>pg_backend_pid()").fetchone()[0]
        if active: raise RuntimeError('The leased database has another active query')
        settings = dict(c.execute("SELECT name,setting FROM pg_settings WHERE name=ANY(%s)",
            (['data_directory','shared_buffers','work_mem','temp_file_limit',
              'max_parallel_workers_per_gather','server_version'],)).fetchall())
        if Path(settings['data_directory']).resolve() != Path(lane['pgdata']).resolve():
            raise ValueError('Database data directory differs from allocation')
        local = c.execute('SELECT spcname,pg_tablespace_location(oid) FROM pg_tablespace WHERE spcname=%s',
                          (lane['temp_tablespace_name'],)).fetchall()
        if len(local) != 1 or not local[0][1].startswith('/dev/shm/'):
            raise ValueError('Expected a RAM-backed query temporary tablespace')
    return dict(hostname=socket.gethostname(), lane=lane, settings=settings,
                temp_tablespace=local[0], at=time.time())


def run_task(task, lane, resource):
    from backends import LLM, FSBO, oracle
    from method import Journal, optimize, best
    from warm import warm_start
    recipe = verify()
    policy = read('batch_policy.json')
    folder = ROOT/'tasks'/task
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(recipe_sha256=digest(ROOT/'recipe.json'), task=task,
                    resource_profile_sha256=resource['profile_sha256'])
    raw_oracle = oracle(task, recipe['timeout_seconds'])
    def evaluate(plan):
        result = raw_oracle(plan)
        return dict(result, evaluation_host=socket.gethostname(), database_slot=lane['slot'],
                    database_port=lane['db_port'], resource_profile_sha256=resource['profile_sha256'])
    generate = LLM(recipe, 'warm_start', 'http://127.0.0.1:22110')
    warm = Journal(folder/'warm.sqlite',dict(identity,stage='warm30'))
    try:
        state = warm_start(warm,task,recipe,generate,evaluate,
                           paused=lambda:(ROOT/'PAUSE').exists())
        pool = state['rows']
        atomic(folder/'warm_complete.json',dict(identity,rows=pool,at=time.time()))
    finally: warm.close()
    generate = LLM(recipe,'orpo','http://127.0.0.1:22110')
    fsbo = FSBO(recipe,task,pool)
    journal = Journal(folder/'optimization.sqlite',dict(identity,stage='optimization'))
    try:
        state = optimize(journal,task,recipe,policy,pool,generate,evaluate,fsbo,
                         paused=lambda:(ROOT/'PAUSE').exists())
        if len(state['rows']) != 800 or len(state['events']) != 77:
            raise ValueError('Expected warm30 plus 77 batches of ten')
        atomic(folder/'complete.json',dict(identity,status='complete',rows=state['rows'],
            completed_rounds=80,best_runtime=best(state['rows']),events=state['events'],at=time.time()))
    finally:
        journal.close()
        fsbo.close()


def worker(host,index):
    from method import SafePause
    verify()
    lane=lane_for(host,index)
    configure(lane)
    with lock(Path(lane['pgdata'])/'.bolt_cpu_use.lock'):
        resource_path=ROOT/'evidence'/f'{host}.slot{index:02}.json'
        resource=json.loads(resource_path.read_text())
        inspect_lane(lane)
        for task in read('recipe.json')['tasks']:
            if (ROOT/'PAUSE').exists():return
            folder=ROOT/'tasks'/task
            if (folder/'error.json').exists() or completed(task):continue
            try:claim=lock(folder/'task.lock')
            except BlockingIOError:continue
            with claim:
                if completed(task) or (folder/'error.json').exists():continue
                status=ROOT/'services'/f'{host}.worker{index:02}.json'
                atomic(status,dict(status='running',task=task,host=host,index=index,
                                   pid=os.getpid(),at=time.time()))
                try:run_task(task,lane,resource)
                except SafePause:
                    return
                except Exception as exc:
                    atomic(folder/'error.json',dict(task=task,error=repr(exc),
                        traceback=traceback.format_exc(),host=host,index=index,at=time.time()))
                    # Do not pause healthy lanes or retry uncertain SQL.
                    print(f'{task} held for inspection: {exc!r}',flush=True)
        atomic(ROOT/'services'/f'{host}.worker{index:02}.json',dict(
            status='idle',host=host,index=index,pid=os.getpid(),at=time.time()))


def host_loop(host):
    with lock(ROOT/'services'/f'{host}.host.lock'):
        verify()
        children={}
        try:
            while not (ROOT/'PAUSE').exists():
                for index,lane in enumerate(read('allocation.json')['hosts'][host]['slots']):
                    if index in children and children[index].poll() is None:continue
                    if not any(not (ROOT/'tasks'/t/'error.json').exists() and not completed(t)
                               for t in read('recipe.json')['tasks']):continue
                    logfile=ROOT/'logs'/f'{host}.worker{index:02}.log'
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',
                        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED='1',
                        PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
                        PYTHONPATH=str(ROOT/'query_deps'))
                    with logfile.open('ab',buffering=0) as log:
                        children[index]=subprocess.Popen([sys.executable,str(Path(__file__)),
                            'worker','--host',host,'--index',str(index)],env=env,
                            stdout=log,stderr=subprocess.STDOUT)
                alive={str(i):p.pid for i,p in children.items() if p.poll() is None}
                atomic(ROOT/'services'/f'{host}.host.json',dict(
                    status='running' if alive else 'idle',host=host,hostname=socket.gethostname(),
                    pid=os.getpid(),workers=alive,at=time.time()))
                if not alive:break
                time.sleep(15)
        finally:
            # A requested PAUSE drains workers at journal boundaries.
            for proc in children.values():proc.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['worker','host'])
    parser.add_argument('--host',required=True)
    parser.add_argument('--index',type=int,default=0)
    args=parser.parse_args()
    if args.command=='worker':worker(args.host,args.index)
    else:host_loop(args.host)
