"""One owned disk-backed recovery lane from an offline, verified PG cluster."""
import hashlib
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'operations'))
import runtime as rt

SOURCE = Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/databases/LLMOptimizer4/w22')
PG = Path('/root/data/cys/envs/pg16/bin')
TARGET = HERE / 'recovery_database_LLMOptimizer4'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    rt.verify()
    assert socket.gethostname() == rt.load(ROOT / 'operations/LLMOptimizer4.extra_preflight.json')['databases'][0]['hostname']
    assert not (SOURCE / 'postmaster.pid').exists()
    control = (SOURCE / 'global/pg_control').read_bytes()
    state = subprocess.check_output([str(PG / 'pg_controldata'), str(SOURCE)], text=True, env=rt.environment())
    assert 'Database cluster state:               shut down' in state
    assert set(range(60,64)).issubset(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {63})
    fs = os.statvfs('/root/data')
    assert fs.f_bavail * fs.f_frsize > 100 * 2**30
    with rt.lock(ROOT / 'locks/standby.provision.lock'):
        if (HERE / 'standby.ready.json').exists():
            return
        assert not (TARGET / 'data/postmaster.pid').exists()
        files = []
        def copy(src, dst):
            dst.mkdir(parents=True, exist_ok=True)
            os.chown(dst, 10000, 10000)
            dst.chmod(0o700)
            for old in sorted(src.iterdir()):
                new = dst / old.name
                if old.is_symlink():
                    assert src == SOURCE / 'pg_tblspc'
                    location = TARGET / 'tablespaces' / old.name
                    copy(old.resolve(), location)
                    if new.is_symlink():
                        assert new.resolve() == location
                    else:
                        assert not new.exists()
                        new.symlink_to(location)
                        os.lchown(new, 10000, 10000)
                elif old.is_dir():
                    copy(old, new)
                else:
                    before = old.stat()
                    expected = sha(old)
                    if not new.exists() or new.stat().st_size != before.st_size or sha(new) != expected:
                        temp = new.with_name(new.name + '.copying')
                        with old.open('rb') as reader, temp.open('wb') as writer:
                            while chunk := reader.read(8 << 20):
                                writer.write(chunk)
                        assert sha(temp) == expected
                        os.replace(temp, new)
                    after = old.stat()
                    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
                    os.chown(new, 10000, 10000)
                    os.chmod(new, before.st_mode & 0o777)
                    files.append(dict(path=str(new), size=before.st_size, sha256=expected))
        copy(SOURCE, TARGET / 'data')
        assert control == (SOURCE / 'global/pg_control').read_bytes()
        assert not (SOURCE / 'postmaster.pid').exists()
        rt.atomic(HERE / 'standby.copy.json', dict(source=str(SOURCE), files=files,
            copied_bytes=sum(f['size'] for f in files), at=time.time()))
        sock = Path('/tmp/semanticopt_recovery_25912')
        sock.mkdir(exist_ok=True)
        os.chown(sock, 10000, 10000)
        sock.chmod(0o700)
        options = ['-p','25912','-h','127.0.0.1','-k',str(sock)]
        for k,v in dict(dynamic_library_path='/root/data/cys/envs/hpo_benchmark/lib:/root/data/cys/envs/pg16/lib',
            dynamic_shared_memory_type='sysv',max_connections=12,shared_buffers='1GB',work_mem='64MB',
            max_parallel_workers_per_gather=2,max_parallel_workers=2,temp_file_limit='2GB',
            autovacuum='off',default_transaction_read_only='on').items():
            options += ['-c', f'{k}={v}']
        subprocess.run(['setpriv','--reuid=10000','--regid=10000','--clear-groups','taskset','-c','60,61,62',
            str(PG / 'pg_ctl'),'-D',str(TARGET / 'data'),'-l',str(TARGET / 'data/standby.log'),
            '-o',shlex.join(options),'-w','-t','90','start'],check=True,cwd='/tmp',env=rt.environment(),timeout=120)
        import psycopg
        from psycopg import sql
        with psycopg.connect(host='127.0.0.1',port=25912,dbname='imdb',user='imdb',password='imdb',
                              autocommit=True,connect_timeout=10) as conn:
            conn.execute('SET default_transaction_read_only=off')
            conn.execute("ALTER DATABASE imdb SET temp_tablespaces='query_hybrid_temp'")
        spec = dict(slot=12,index=32,host='LLMOptimizer4',cpus=[60,61,62,63],optimizer_cpu=63,
            postgres_cpus=[60,61,62],db_port=25912,pgdata=str(TARGET / 'data'),existing=True,
            temp_tablespace_name='query_hybrid_temp',local_temp_tablespace_dir=str(TARGET / 'tablespaces/32776'),
            disk_temp_tablespace_dir=str(TARGET / 'tablespaces/32776'),temporary_storage='persistent_disk')
        with rt.lock(TARGET / 'data/.bolt_cpu_use.lock'):
            checked = rt.pgcheck(spec)
        rt.atomic(HERE / 'standby.ready.json', dict(host='LLMOptimizer4',spec=spec,check=checked,at=time.time()))
        print(rt.canonical(dict(status='ready',port=25912,copied_bytes=sum(f['size'] for f in files))),flush=True)


if __name__ == '__main__':
    main()
