"""Six-replica, generation-only query warm starts with durable offline validation.

No database connection or measurement is permitted in this program. The original
warm-start prompt/template/sampling are reused; invalid or duplicate answers are
resampled, never repaired or replaced with random plans.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import queue
import random
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / 'recipe.json').read_text())
sys.path.insert(0, CFG['source_code'])
from query_data import build_prompt, canonicalize, definition, parse_action, plan_key
from query_protocol import atomic, digest as file_digest
from qwen_inference_transport import digest, http_json, model_identity


def forbid_database_connections():
    import psycopg
    def forbidden(*args, **kwargs):
        raise RuntimeError('SQL connections are disabled for generation-only warm starts')
    psycopg.connect = forbidden
    psycopg.Connection.connect = forbidden
    psycopg.AsyncConnection.connect = forbidden


@lru_cache(maxsize=200)
def spec(task):
    from workload.workloads import WorkloadSpec, OracleCodec
    return WorkloadSpec.from_definition(definition(task)[0], OracleCodec.Aliases)


def validate(task, text, seen):
    from oracle.oracle import plan_has_crossjoin
    plan = parse_action(text, task)
    key = plan_key(plan)
    if key in seen:
        raise ValueError('Duplicate of original30 or already accepted additional plan')
    if plan_has_crossjoin(spec(task), list(plan)):
        raise ValueError('Disconnected join (cross join) is excluded from additional warm starts')
    return plan, key


def inputs():
    if file_digest(CFG['pool_path']) != CFG['pool_sha256']:
        raise ValueError('Original warm30 pool changed')
    pool = json.loads(Path(CFG['pool_path']).read_text())['tasks']
    if len(CFG['tasks']) != 200 or len(set(CFG['tasks'])) != 200:
        raise ValueError('Expected exactly200 distinct held-out tasks')
    for path, expected in CFG['pinned_source'].items():
        if file_digest(path) != expected:
            raise ValueError('Pinned source changed: ' + path)
    if model_identity(CFG['models']['warm_start']['identity']['base'], None) != CFG['models']['warm_start']['identity']:
        raise ValueError('Model/tokenizer identity differs from original warm-start model')
    for task in CFG['tasks']:
        rows = pool[task]
        if len(rows) != 30 or len({plan_key(r['plan']) for r in rows}) != 30:
            raise ValueError('Original warm30 rows must be distinct: ' + task)
        for row in rows:
            canonicalize(task, row['plan'], strict=True)
    return pool


def verify_weights():
    ref = json.loads((ROOT / 'model_weight_reference.json').read_text())
    model = Path(CFG['models']['warm_start']['identity']['base'])
    checked = {}
    for name, expected in ref['shards'].items():
        actual = file_digest(model / name)
        if actual != expected:
            raise ValueError('Warm model shard mismatch: ' + name)
        checked[name] = actual
        atomic(ROOT / 'weight_verification.json', dict(status='verifying', checked=len(checked), total=len(ref['shards']), at=time.time()))
    atomic(ROOT / 'weight_verification.json', dict(status='verified', shards=checked, at=time.time()))


def seed_for(task, attempt):
    return int(hashlib.sha256(f"{CFG['name']}/{CFG['seed']}/{task}/{attempt}".encode()).hexdigest()[:15], 16)


def request(task, attempt):
    body = dict(identity=CFG['models']['warm_start']['identity'],
        messages=build_prompt(task, [], sft=True)[0],
        settings=dict(CFG['sampling_by_stage']['warm_start'], enable_thinking=False),
        task=CFG['name'] + '/warm_start/' + task,
        rng=dict(seed=seed_for(task, attempt), cuda_rng=None), use_s1b_template=True,
        namespace=dict(campaign=CFG['name'], stage='additional_warm20', task=task, attempt=attempt))
    body['request_id'] = digest(body)
    return body


def load_task(task, pool):
    root = ROOT / 'runs' / task
    root.mkdir(parents=True, exist_ok=True)
    seen = {plan_key(r['plan']) for r in pool[task]}
    accepted = []
    rejected = []
    n = 0
    # Replay saved answers in generation order, including a response written just
    # before a coordinator exit. At most one request per task is ever in flight.
    while (root / f'attempt{n:04d}.response.json').exists():
        body = request(task, n)
        saved = json.loads((root / f'attempt{n:04d}.request.json').read_text())
        response = json.loads((root / f'attempt{n:04d}.response.json').read_text())
        if saved != body or response['request_id'] != body['request_id'] or response['identity'] != body['identity']:
            raise ValueError('Saved generation identity/request mismatch')
        try:
            plan, key = validate(task, response['text'], seen)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            rejected.append(dict(attempt=n, reason=str(exc)))
        else:
            seen.add(key)
            accepted.append(dict(plan=plan, generation_attempt=n, request_id=body['request_id'],
                seed=body['rng']['seed'], source='trained_warm_start_model', validated=True,
                evaluated=False, cross_join=False))
        n += 1
    fallback_path = root / 'random_fallback.json'
    if fallback_path.exists():
        fallback = json.loads(fallback_path.read_text())
        for row in fallback['accepted']:
            plan, key = validate(task, json.dumps({'plan': row['plan']}), seen)
            seen.add(key)
            accepted.append(row)
    return root, seen, accepted, rejected, n


def write_task(task, root, accepted, rejected, attempts, stage, **extra):
    record = dict(task=task, stage=stage, accepted=len(accepted), target=20,
        attempts=attempts, rejected=len(rejected), rejected_reasons=rejected,
        sql_evaluations=0, generation_only=True, at=time.time(), **extra)
    record.update(model_plans=sum(r['source']=='trained_warm_start_model' for r in accepted),
        random_fallback_plans=sum(r['source']=='random_valid_fallback' for r in accepted),
        llm_attempt_cap=CFG['maximum_attempts_per_task'],
        historical_attempts_above_cap=max(0, attempts-CFG['maximum_attempts_per_task']))
    atomic(root / 'accepted.json', dict(task=task, plans=accepted, evaluated=False))
    atomic(root / 'status.json', record)


def fill_random(task, root, seen, accepted):
    from random_plans import query_proposal
    path = root / 'random_fallback.json'
    fallback = json.loads(path.read_text()) if path.exists() else dict(task=task, draws=0,
        accepted=[], rejected=[], policy='user_approved_cap40_random_valid_unique',
        amendment_sha256=file_digest(ROOT/'amendments/cap40_randomfill_20261202/policy.json'))
    d, codec, _, _ = definition(task)
    while len(accepted) < 20 and fallback['draws'] < CFG['maximum_random_draws_per_task']:
        if (ROOT/'PAUSE').exists():
            return
        draw = fallback['draws']
        seed = int(hashlib.sha256(f"{CFG['name']}/{task}/random_fallback/{draw}/{CFG['seed']}".encode()).hexdigest()[:15],16)
        try:
            raw = query_proposal(d, codec, random.Random(seed))['plan']
            plan, key = validate(task, json.dumps({'plan':raw}), seen)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            fallback['rejected'].append(dict(draw=draw,seed=seed,reason=str(exc)))
        else:
            row = dict(plan=plan, source='random_valid_fallback', random_seed=seed,
                random_draw=draw, validated=True, evaluated=False, cross_join=False)
            seen.add(key)
            fallback['accepted'].append(row)
            accepted.append(row)
        fallback['draws'] += 1
        atomic(path, fallback)


def generate_task(task, url, pool):
    root, seen, accepted, rejected, attempt = load_task(task, pool)
    started = time.time()
    write_task(task, root, accepted, rejected, attempt, 'generating', replica_url=url)
    while len(accepted) < 20 and attempt < CFG['maximum_attempts_per_task']:
        if (ROOT / 'PAUSE').exists():
            write_task(task, root, accepted, rejected, attempt, 'paused')
            return
        body = request(task, attempt)
        request_path = root / f'attempt{attempt:04d}.request.json'
        if request_path.exists() and json.loads(request_path.read_text()) != body:
            raise ValueError('Persisted request differs from deterministic request')
        atomic(request_path, body)
        write_task(task, root, accepted, rejected, attempt, 'inference', replica_url=url, pending_request=body['request_id'])
        # Inference is safe to repeat after transport loss: no SQL is performed.
        response = http_json(url + '/generate', body, timeout=1800)
        if response.get('request_id') != body['request_id'] or response.get('identity') != body['identity']:
            raise ValueError('Live inference identity/request mismatch')
        atomic(root / f'attempt{attempt:04d}.response.json', response)
        try:
            plan, key = validate(task, response['text'], seen)
        except (ValueError, TypeError, KeyError, IndexError) as exc:
            rejected.append(dict(attempt=attempt, reason=str(exc)))
        else:
            seen.add(key)
            accepted.append(dict(plan=plan, generation_attempt=attempt, request_id=body['request_id'],
                seed=body['rng']['seed'], source='trained_warm_start_model', validated=True,
                evaluated=False, cross_join=False))
        attempt += 1
        write_task(task, root, accepted, rejected, attempt, 'generating', replica_url=url)
    if len(accepted) < 20:
        write_task(task, root, accepted, rejected, attempt, 'random_valid_fallback')
        fill_random(task, root, seen, accepted)
    if len(accepted) != 20:
        write_task(task, root, accepted, rejected, attempt,
            'paused' if (ROOT/'PAUSE').exists() else 'needs_attention_maximum_attempts')
        return
    write_task(task, root, accepted, rejected, attempt, 'complete', elapsed_this_session=time.time()-started)
    atomic(root / 'complete.json', dict(task=task, count=20, evaluated=False,
        accepted_sha256=file_digest(root/'accepted.json'), recipe_sha256=file_digest(ROOT/'recipe.json'),
        sql_sha256=file_digest(definition(task)[3]), at=time.time()))


def snapshot(stage, **extra):
    statuses = [json.loads(p.read_text()) for p in (ROOT/'runs').glob('*/status.json')]
    d = dict(stage=stage, total_tasks=200, completed_tasks=sum(s['stage']=='complete' for s in statuses),
        accepted_plans=sum(s['accepted'] for s in statuses), target_plans=4000,
        attempts=sum(s['attempts'] for s in statuses), rejections=sum(s['rejected'] for s in statuses),
        sql_evaluations=0, generation_only=True, configured_replicas=6, replicas_per_gpu=3,
        task_errors=[s for s in statuses if s['stage'] in ('error','needs_attention_maximum_attempts')],
        at=time.time(), **extra)
    d.update(model_plans=sum(s.get('model_plans',s['accepted']) for s in statuses),
        random_fallback_plans=sum(s.get('random_fallback_plans',0) for s in statuses),
        llm_attempt_cap=CFG['maximum_attempts_per_task'])
    atomic(ROOT/'status.json', d)
    return d


def verify_output(pool, require_complete=True):
    tasks = {}
    for task in CFG['tasks']:
        root = ROOT/'runs'/task
        rows = json.loads((root/'accepted.json').read_text())['plans']
        if require_complete and len(rows) != 20:
            raise ValueError('Incomplete output: '+task)
        seen = {plan_key(r['plan']) for r in pool[task]}
        for row in rows:
            plan, key = validate(task, json.dumps({'plan':row['plan']}), seen)
            if row['source']=='trained_warm_start_model':
                body = json.loads((root/f"attempt{row['generation_attempt']:04d}.request.json").read_text())
                response = json.loads((root/f"attempt{row['generation_attempt']:04d}.response.json").read_text())
                if body != request(task,row['generation_attempt']) or response['identity'] != body['identity'] or response['request_id'] != body['request_id']:
                    raise ValueError('Output provenance mismatch')
                raw, _ = validate(task, response['text'], seen)
                if plan_key(raw) != key:
                    raise ValueError('Output differs from raw model action')
            elif row['source']=='random_valid_fallback':
                fallback=json.loads((root/'random_fallback.json').read_text())
                if row not in fallback['accepted'] or fallback['amendment_sha256']!=file_digest(ROOT/'amendments/cap40_randomfill_20261202/policy.json'):
                    raise ValueError('Random fallback provenance mismatch')
                expected_seed=int(hashlib.sha256(f"{CFG['name']}/{task}/random_fallback/{row['random_draw']}/{CFG['seed']}".encode()).hexdigest()[:15],16)
                if row['random_seed']!=expected_seed:
                    raise ValueError('Random fallback seed mismatch')
            else:
                raise ValueError('Unknown proposal source')
            if row['evaluated'] is not False:
                raise ValueError('Generation output must not contain evaluated rows')
            seen.add(key)
        tasks[task] = rows
    output = dict(tasks=tasks, generation_only=True, evaluated=False, sql_evaluations=0,
        recipe_sha256=file_digest(ROOT/'recipe.json'), original_warm30_pool_sha256=CFG['pool_sha256'])
    output.update(model_plans=sum(row['source']=='trained_warm_start_model' for rows in tasks.values() for row in rows),
        random_fallback_plans=sum(row['source']=='random_valid_fallback' for rows in tasks.values() for row in rows))
    atomic(ROOT/'additional20_validated_pool.json', output)
    atomic(ROOT/'COMPLETED.json', dict(tasks=len(tasks), accepted=sum(map(len,tasks.values())),
        output_sha256=file_digest(ROOT/'additional20_validated_pool.json'),
        model_plans=output['model_plans'], random_fallback_plans=output['random_fallback_plans'],
        sql_evaluations=0, generation_only=True, at=time.time()))
    return output


def run():
    forbid_database_connections()
    pool = inputs()
    snapshot('verifying_weights_and_waiting_for_six_replicas')
    verify_weights()
    urls = [f'http://127.0.0.1:{25700+i}' for i in range(6)]
    deadline = time.time()+1800
    while True:
        ready=[]
        for url in urls:
            try:
                h=http_json(url+'/health',timeout=2)
                if h.get('ready') and h['identities']==[CFG['models']['warm_start']['identity']]:
                    ready.append(dict(url=url,health=h))
            except Exception:
                pass
        snapshot('waiting_for_six_replicas', ready_replicas=len(ready))
        if len(ready)==6:
            atomic(ROOT/'six_replicas_verified.json',dict(replicas=ready,at=time.time()))
            break
        if time.time()>deadline:
            raise RuntimeError('Six replicas did not become ready within30minutes')
        time.sleep(10)
    jobs=queue.Queue()
    for task in CFG['tasks']:
        jobs.put(task)
    failures=[]
    def worker(url):
        while not (ROOT/'PAUSE').exists():
            try:
                task=jobs.get_nowait()
            except queue.Empty:
                return
            try:
                generate_task(task,url,pool)
            except Exception as exc:
                root=ROOT/'runs'/task
                d=json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else dict(task=task,accepted=0,attempts=0,rejected=0)
                d.update(stage='error',error=str(exc),traceback=traceback.format_exc(),at=time.time())
                atomic(root/'status.json',d)
                failures.append(task)
                return  # Do not drain more tasks into a failing inference endpoint.
            finally:
                jobs.task_done()
    with ThreadPoolExecutor(max_workers=6) as executor:
        futures=[executor.submit(worker,url) for url in urls]
        while not all(f.done() for f in futures):
            snapshot('generating')
            time.sleep(10)
        for f in futures:
            f.result()
    d=snapshot('validating_final_output')
    if d['completed_tasks']==200:
        verify_output(pool)
        snapshot('complete')
    else:
        snapshot('paused' if (ROOT/'PAUSE').exists() else 'needs_attention')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    with (ROOT/'generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.verify_only:
            forbid_database_connections()
            verify_output(inputs())
        else:
            try:
                run()
            except Exception as exc:
                snapshot('failed',error=str(exc),traceback=traceback.format_exc())
                raise


if __name__=='__main__':
    main()
