"""Own only the additional author VAE services and their SSH forwards."""
import argparse
import concurrent.futures
import json
import socket
import sys
import time
import urllib.request
from pathlib import Path

OP = Path(__file__).resolve().parent
sys.path.insert(0, str(OP.parents[1]))
from common import *


def policy():
    cfg = load(OP/'allocation.json')
    for name, expected in load(OP/'pins.json').items():
        assert sha(OP/name) == expected, name
    return cfg


def launch(command, label, host):
    folder = OP/host
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/(label+'.log')).open('ab', buffering=0) as log:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                 stderr=subprocess.STDOUT, env=environment(), start_new_session=True)
    record = dict(pid=child.pid, start_ticks=ticks(child.pid), host=host, command=command)
    atomic(folder/(label+'.json'), record)
    return record


def endpoint(url, expected):
    with urllib.request.urlopen(url+'/health', timeout=30) as response:
        health = json.load(response)
    assert health['checkpoint_sha256'] == expected
    assert health['status'] == 'ready' and health['oracle_calls'] == 0
    return dict(url=url, pid=health['pid'], checkpoint_sha256=health['checkpoint_sha256'])


def supervise(host):
    cfg = policy()
    assert socket.gethostname() == cfg['hosts'][host]
    folder = OP/host
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder/'services.lock'):
        atomic(folder/'services_process.json', dict(host=host, pid=os.getpid(), start_ticks=ticks(os.getpid())))
        records, attempts = {}, {}
        while not (OP/'STOP_services').exists():
            cfg = policy()
            if all((ROOT/'runs'/t/'complete.json').exists() for t in recipe()['tasks']):
                break
            if host == 'LLMOptimizer3':
                labels = []
                admitted = 0
                for spec in cfg['vae_workers']:
                    label = 'vae'+str(spec['index'])
                    labels.append(label)
                    record = records.get(label) or load(folder/(label+'.json'), {})
                    if alive(record):
                        records[label] = record
                        continue
                    if attempts.get(label, 0) >= 3:
                        continue
                    mem = resources()
                    if admitted >= 2 or (mem['memory_limit']-mem['memory_bytes'])/2**30 < 12:
                        break
                    # Refuse to replace a listener owned by another service.
                    probe = socket.socket()
                    try:
                        probe.bind(('127.0.0.1', spec['port']))
                    finally:
                        probe.close()
                    command = [PYTHON, '-u', cfg['vae_service'], '--gpu', str(spec['gpu']),
                        '--cpu', str(spec['cpu']), '--port', str(spec['port']), '--token-file', cfg['token_file'],
                        '--native', cfg['native'], '--memory-fraction', '.02']
                    records[label] = launch(command, label, host)
                    attempts[label] = attempts.get(label, 0)+1
                    admitted += 1
            else:
                label = 'additional_vae_forward'
                labels = [label]
                record = records.get(label) or load(folder/(label+'.json'), {})
                if not alive(record) and attempts.get(label, 0) < 3:
                    key = 'bolt_focus' if host == 'LLMOptimizer4' else 'bolt_cpu5'
                    command = ['ssh', '-N', '-T', '-i', '/root/.ssh/'+key+'_vae',
                        '-o', 'IdentitiesOnly=yes', '-o', 'UserKnownHostsFile=/root/.ssh/'+key+'_known_hosts',
                        '-o', 'StrictHostKeyChecking=yes', '-o', 'ExitOnForwardFailure=yes',
                        '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', '-p', '36449']
                    for spec in cfg['vae_workers']:
                        command += ['-L', f"127.0.0.1:{spec['forward_port']}:127.0.0.1:{spec['port']}"]
                    command += ['root@ssh-cn-huabei1.ebcloud.com']
                    record = launch(command, label, host)
                    attempts[label] = attempts.get(label, 0)+1
                records[label] = record
            live = sum(alive(records.get(label)) for label in labels)
            atomic(folder/'services_status.json', dict(host=host, live=live, expected=24 if host=='LLMOptimizer3' else 1,
                records=records, attempts=attempts, memory_headroom_GiB=(resources()['memory_limit']-resources()['memory_bytes'])/2**30))
            time.sleep(10)


def check(host):
    cfg = policy()
    assert socket.gethostname() == cfg['hosts'][host]
    ports = range(23300, 23348) if host == 'LLMOptimizer3' else range(24300, 24348)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        checked = list(pool.map(lambda port: endpoint('http://127.0.0.1:'+str(port), cfg['author_sha256']), ports))
    atomic(OP/host/'all48_vae_verified.json', dict(host=host, healthy=len(checked), services=checked))
    print(json.dumps(dict(host=host, healthy=len(checked))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=['supervise', 'check'])
    parser.add_argument('host', choices=['LLMOptimizer3', 'LLMOptimizer4', 'LLMOptimizer5'])
    args = parser.parse_args()
    (supervise if args.role == 'supervise' else check)(args.host)
