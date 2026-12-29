#!/usr/bin/env python3
"""Durable query and TaskSet GPU→CPU cycles through the registered 200 tasks."""
import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common import *

LOOP_ID = 'bolt-query-taskset-overnight-20261224'
LOOP_STATE = Path('/root/.codex/loops') / LOOP_ID / 'state.json'


class Controller:
    def __init__(self, interval):
        self.interval = interval
        self.state_path = OPS / 'state.json'
        self.state = read(self.state_path) if self.state_path.exists() else dict(jobs={}, domains={}, backups={})
        self.children = {}

    def save(self):
        atomic(self.state_path, self.state)

    def resize_request(self):
        path = OPS / 'RESIZE_REQUEST.json'
        return read(path) if path.exists() else None

    @staticmethod
    def gpu_stage(key):
        domain = key.split('-', 1)[0]
        if domain not in GPU_GROUPS:
            return None
        if key.endswith('-train'):
            return domain, key
        if '-generate-' in key:
            return domain, key.rsplit('-', 1)[0]
        return None

    def gpu_stage_available(self, key):
        stage = self.gpu_stage(key)
        if stage is None:
            return True
        domain, group = stage
        same_group = False
        for other_key, record in self.state['jobs'].items():
            other = self.gpu_stage(other_key)
            if other is None or not alive(record):
                continue
            other_domain, other_group = other
            if not set(GPU_GROUPS[domain]).intersection(GPU_GROUPS[other_domain]):
                continue
            if group != other_group:
                return False
            same_group = True
        # The durable PID record reserves the GPUs before model loading starts.
        # Workers of one generation may join that reservation; other stages wait.
        return same_group or self.gpu_idle(domain)

    def run_job(self, key, command, env=None, retries=3):
        record = self.state['jobs'].get(key, {})
        child = self.children.get(key)
        rc = child.poll() if child else None
        if rc is None and alive(record):
            return 'running'
        request = self.resize_request()
        if request and not (key.startswith('backup-') or key.startswith(
                f"{request['domain']}-{request['cohort']}-generate-")):
            return 'held_for_gpu_resize'
        if record.get('status') in ['complete', 'held']:
            return record['status']
        if record and record.get('status') == 'running':
            # A controller restart cannot infer an orphan's exit code. A rerun
            # checks each stage's durable completion record before doing work.
            record['status'] = 'complete' if rc == 0 else 'retry_wait'
            record['returncode'] = rc
            record['finished_at'] = time.time()
            self.save()
            if rc == 0:
                return 'complete'
        if retries is not None and record.get('attempts', 0) >= retries:
            record['status'] = 'held'
            self.state['jobs'][key] = record
            self.save()
            return 'held'
        if record.get('finished_at', 0) + self.interval > time.time():
            return 'retry_wait'
        if not self.gpu_stage_available(key):
            return 'waiting_for_shared_gpus'
        logfile = OPS / 'logs' / (key.replace('/', '_') + '.log')
        logfile.parent.mkdir(exist_ok=True)
        with logfile.open('a') as stream:
            stream.write(json.dumps(dict(event='launch', command=command, at=time.time())) + '\n')
            stream.flush()
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, env=env or process_env(), cwd=str(OPS), start_new_session=True)
        self.children[key] = child
        self.state['jobs'][key] = dict(status='running', pid=child.pid, start_ticks=ticks(child.pid),
            attempts=record.get('attempts', 0) + 1, command=command, log=str(logfile), at=time.time())
        self.save()
        return 'running'

    def backup(self, domain, cohort, kind):
        key = f'{domain}-{cohort}-{kind}'
        receipt = OPS / 'backups' / key / 'hf_publication.json'
        if receipt.exists():
            self.state['backups'][key] = dict(status='verified', receipt=str(receipt))
        else:
            self.state['backups'].setdefault(key, dict(status='queued', domain=domain, cohort=cohort, kind=kind))

    def backup_tick(self):
        # One uploader, separate from scientific/GPU progression. Failed uploads
        # remain queued and retry; they never become completion receipts.
        for key, job in self.state['backups'].items():
            receipt = OPS / 'backups' / key / 'hf_publication.json'
            if receipt.exists():
                job.update(status='verified', receipt=str(receipt))
                continue
            command = [TRAIN_PY, str(OPS / 'stages.py'), 'backup', '--domain', job['domain'],
                       '--cohort', str(job['cohort']), '--kind', job['kind']]
            upload_env = process_env()
            upload_env['HF_HUB_OFFLINE'] = '0'
            status = self.run_job('backup-' + key, command, env=upload_env, retries=None)
            job['status'] = status
            return

    def gpu_idle(self, domain):
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
            '--format=csv,noheader,nounits'], text=True, timeout=15)
        used = {int(line.split(',')[0]):int(line.split(',')[1]) for line in output.splitlines()}
        return all(gpu in used and used[gpu] < 100 for gpu in GPU_GROUPS[domain])

    def generation_complete(self, domain, cohort):
        out = generation(domain, cohort)
        expected = 20 if domain == 'query' else 10
        for task in cohort_tasks(domain, cohort):
            path = out / (task + '.json')
            if not path.exists():
                return False
            saved = read(path)
            assert saved['task'] == task and saved['cohort'] == cohort
            assert len(saved['items']) == expected
        if not (out / 'COMPLETE.json').exists():
            trained = read(stage_root(domain, cohort - 1) / 'TRAINED.json')
            atomic(out / 'COMPLETE.json', dict(domain=domain, cohort=cohort, tasks=50,
                configurations=expected * 50, items_per_task=expected, model=trained['model'],
                weights_sha256=trained['weights_sha256'], evaluated=False,
                files={task:sha(out / (task + '.json')) for task in cohort_tasks(domain, cohort)},
                at=time.time()))
        return True

    def advance(self, domain, completed):
        root = stage_root(domain, completed)
        cohort = completed + 1
        state = self.state['domains'][domain]
        if not (root / 'prepared.json').exists():
            state['stage'] = 'building_cumulative_training_data'
            state['job_status'] = self.run_job(f'{domain}-{completed}-build', [EVAL_PY,
                str(OPS / 'stages.py'), 'build', '--domain', domain, '--cohort', str(completed)])
            return False
        if not (root / 'TRAINED.json').exists():
            key = f'{domain}-{completed}-train'
            record = self.state['jobs'].get(key, {})
            if not alive(record) and not self.gpu_idle(domain):
                state['stage'] = 'waiting_for_assigned_gpus'
                return False
            state['stage'] = 'training_from_base'
            state['training_tasks'] = completed * 50
            training_env = process_env(','.join(map(str, GPU_GROUPS[domain])))
            training_env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
            state['job_status'] = self.run_job(key,
                [TRAIN_PY, str(OPS / 'train.py'), '--domain', domain, '--cohort', str(completed)],
                env=training_env)
            return False
        self.backup(domain, completed, 'training')
        out = generation(domain, cohort)
        out.mkdir(parents=True, exist_ok=True)
        if not self.generation_complete(domain, cohort):
            state['stage'] = 'generating_configurations'
            state['generation_cohort'] = cohort
            state['generated_tasks'] = sum((out / (task + '.json')).exists()
                for task in cohort_tasks(domain, cohort))
            # Four independent model instances on each of the domain's four GPUs.
            statuses = []
            for worker in range(16):
                gpu = GPU_GROUPS[domain][worker // 4]
                statuses.append(self.run_job(f'{domain}-{cohort}-generate-{worker:02}',
                    [EVAL_PY, str(OPS / 'generate.py'), '--domain', domain, '--cohort', str(cohort),
                     '--worker', str(worker)], env=process_env(str(gpu))))
            state['generation_worker_statuses'] = dict(collections.Counter(statuses))
            if all(status == 'complete' for status in statuses) and not self.generation_complete(domain, cohort):
                state['stage'] = 'held_incomplete_generation'
            return False
        # Wait for all owned generator processes to release their models.
        for worker in range(16):
            key = f'{domain}-{cohort}-generate-{worker:02}'
            child = self.children.get(key)
            if child:
                child.poll()
            if alive(self.state['jobs'].get(key, {})):
                state['stage'] = 'generation_complete_releasing_gpu_memory'
                return False
        self.backup(domain, cohort, 'generation')
        if self.resize_request():
            state['stage'] = 'generation_done_waiting_for_backup_and_gpu_resize'
            return False
        target = evaluation(domain, cohort)
        if not (target / 'PREPARED.json').exists():
            state['stage'] = 'preparing_cpu_evaluation'
            state['job_status'] = self.run_job(f'{domain}-{cohort}-prepare', [EVAL_PY,
                str(OPS / 'stages.py'), 'prepare-evaluation', '--domain', domain, '--cohort', str(cohort)])
            return False
        return True

    def ensure_evaluation(self, domain, cohort):
        root = evaluation(domain, cohort)
        if cohort == 2:
            # Existing audited jobs/supervisors own the running cohort.
            return
        if domain == 'taskset':
            self.run_job(f'taskset-{cohort}-cpu', [EVAL_PY, str(root / 'supervise_bolt_workers.py')])
        else:
            allocation = read(root / 'allocation.json')
            for host, settings in allocation['hosts'].items():
                if not settings['slots']:
                    continue
                command = [QUERY_PY, str(root / 'runtime.py'), 'host', '--host', host]
                if host != 'Controller':
                    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host,
                               __import__('shlex').join(command)]
                self.run_job(f'query-{cohort}-cpu-{host}', command)

    def domain_tick(self, domain):
        state = self.state['domains'].setdefault(domain, {})
        state['at'] = time.time()
        holds = OPS / 'DOMAIN_HOLDS.json'
        reason = read(holds).get(domain) if holds.exists() else None
        if reason:
            state.update(stage='held_for_infrastructure_review', hold=reason)
            cohort = state.get('cohort', 3)
            state['evaluation'] = evaluation_progress(domain, cohort)
            return
        for cohort in (2, 3, 4):
            state['cohort'] = cohort
            if cohort > 2 and not self.advance(domain, cohort - 1):
                return
            progress = evaluation_progress(domain, cohort)
            state['evaluation'] = progress
            if progress['complete_tasks'] < 50:
                state['stage'] = 'cpu_evaluating'
                self.ensure_evaluation(domain, cohort)
                return
            evaluation_progress(domain, cohort, verify=True)
            self.backup(domain, cohort, 'evaluation')
        state['stage'] = 'all_200_tasks_accounted_for'

    def tick(self):
        started = time.time()
        for child in self.children.values():
            child.poll()
        request = self.resize_request()
        domains = [request['domain']] if request else ['query', 'taskset']
        if request:
            for domain in ['query', 'taskset']:
                self.state['domains'].setdefault(domain, {})['stage'] = 'held_for_gpu_resize'
        for domain in domains:
            try:
                if request:
                    self.advance(domain, request['cohort'] - 1)
                else:
                    self.domain_tick(domain)
                self.state['domains'][domain].pop('controller_error', None)
            except Exception as exc:
                traceback.print_exc()
                self.state['domains'].setdefault(domain, {})['controller_error'] = dict(
                    error=str(exc), error_type=type(exc).__name__, at=time.time())
        try:
            self.backup_tick()
        except Exception as exc:
            self.state['backup_controller_error'] = dict(error=str(exc), at=time.time())
            traceback.print_exc()
        self.state.update(pid=os.getpid(), start_ticks=ticks(os.getpid()), last_start=started,
            controller_status='active',
            last_finish=time.time(), next_due=started + self.interval, interval_seconds=self.interval,
            gpu_groups=GPU_GROUPS, automatic_hardware_reprovision=False,
            mechanism='detached Python stage controller; GPU processes exit before CPU evaluation')
        self.save()
        atomic(LOOP_STATE, dict(loop_id=LOOP_ID, job='Cumulative BOLT query and TaskSet train/generate/evaluate through 200 tasks',
            targets=['query', 'taskset'], interval_seconds=self.interval, timezone='Asia/Shanghai',
            mechanism=self.state['mechanism'], schedule_id=LOOP_ID, state='active',
            pid=os.getpid(), start_ticks=ticks(os.getpid()), last_start=started,
            last_finish=self.state['last_finish'], next_due=started + self.interval,
            last_result=self.state['domains']))
        if request:
            self.resize_tick(request)

    def resize_tick(self, request):
        """Drain the requested generation and verified uploads before pausing."""
        domain, cohort = request['domain'], request['cohort']
        status = dict(status='draining', at=time.time(), request=request,
                      generated_tasks=sum((generation(domain, cohort) / (task + '.json')).exists()
                          for task in cohort_tasks(domain, cohort)))
        if status['generated_tasks'] != 50 or not self.generation_complete(domain, cohort):
            status['waiting_for'] = 'generation'
        else:
            live = [key for key, record in self.state['jobs'].items() if alive(record)]
            required = set(self.state['backups']) | {f'{domain}-{cohort}-generation'}
            receipts = {key: OPS / 'backups' / key / 'hf_publication.json' for key in required}
            pending = [key for key, path in receipts.items()
                       if not path.exists() or read(path).get('verified') is not True]
            if live:
                status.update(waiting_for='owned_processes', live_jobs=live)
            elif pending:
                status.update(waiting_for='huggingface_verification', pending_backups=pending)
            else:
                output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                    '--format=csv,noheader,nounits'], text=True, timeout=15)
                used = {int(line.split(',')[0]): int(line.split(',')[1])
                        for line in output.splitlines()}
                if not used or any(value >= 100 for value in used.values()):
                    status.update(waiting_for='gpu_release', gpu_memory_mib=used)
                else:
                    status.update(status='ready', waiting_for=None, gpu_memory_mib=used,
                        verified_backups={key:str(path) for key, path in receipts.items()},
                        resume_requires='Remap both domains to available GPUs and serialize GPU stages before clearing PAUSE and RESIZE_REQUEST.json')
                    # PAUSE blocks both the guard and controller before publishing readiness.
                    atomic(OPS / 'PAUSE', dict(reason='safe_gpu_resize', at=time.time()))
                    self.state['controller_status'] = 'paused_for_gpu_resize'
                    self.save()
                    atomic(OPS / 'READY_FOR_4GPUS.json', status)
                    atomic(LOOP_STATE, dict(loop_id=LOOP_ID, state='paused',
                        reason='safe_gpu_resize', at=time.time(), last_result=status))
        atomic(OPS / 'resize_status.json', status)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    assert args.interval >= 15
    with lock(OPS / 'controller.lock'):
        controller = Controller(args.interval)
        atomic(OPS / 'process.json', dict(pid=os.getpid(), start_ticks=ticks(os.getpid()), at=time.time()))
        due = time.monotonic()
        while True:
            if (OPS / 'PAUSE').exists():
                controller.state['controller_status'] = 'paused'
                controller.save()
                atomic(LOOP_STATE, dict(loop_id=LOOP_ID, state='paused', at=time.time()))
                return
            controller.tick()
            if (OPS / 'PAUSE').exists():
                return
            if args.once:
                return
            due += args.interval
            now = time.monotonic()
            if due <= now:
                due += (int((now - due) // args.interval) + 1) * args.interval
            time.sleep(min(args.interval, max(0, due - time.monotonic())))


if __name__ == '__main__':
    main()
