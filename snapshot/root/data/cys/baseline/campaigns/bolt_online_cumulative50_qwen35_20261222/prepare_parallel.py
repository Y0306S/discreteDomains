from pathlib import Path
import fcntl,json,sqlite3,time
from online_common import ROOT,atomic,sha,model_dir,generation_dir,cohort
ops=ROOT/'parallel_generation_20261223'
if (ops/'manifest.json').exists():
    raise SystemExit('Manifest already exists; do not overwrite')
identities={}
locks=[]
for d in ['query','peptide']:
    folder=generation_dir(d)
    lock=(folder/'generation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    identities[d]=json.loads((folder/'identity.json').read_text())
    actual=sha(model_dir(d)/'model.safetensors')
    assert actual==identities[d]['weights_sha256'],d+' model hash mismatch'
    backup=ops/'migration_snapshot'/d;backup.mkdir(parents=True,exist_ok=True)
    atomic(backup/'identity.json',identities[d])
    for task in cohort(d):
        dbpath=folder/(task+'.sqlite')
        if dbpath.exists() and not (folder/(task+'.json')).exists():
            with sqlite3.connect(dbpath) as src,sqlite3.connect(backup/dbpath.name) as dst:
                src.backup(dst)
    atomic(backup/'inventory.json',dict(at=time.time(),completed=[t for t in cohort(d) if (folder/(t+'.json')).exists()]))
manifest=dict(created_at=time.time(),cohort=2,gpus=8,replicas_per_gpu=4,total_replicas=32,
    batch_size=2,query_model_attempt_cap=200,query_shared_starts=30,query_additional_starts=20,
    query_fallback='seeded_distinct_native_random_valid_connected_plans',
    preserve_existing_valid_samples=True,peptide_target=250,peptide_maximum_samples=50000,
    peptide_policy='model_only_same_prompt_temperature_top_p_top_k; resume partial journals',
    peptide_previous_limit=25000,peptide_random_fallback=False,
    code_sha256=sha(ROOT/'generate_parallel.py'),previous_identities=identities,
    original_stop_file='STOP',parallel_stop_file='parallel_generation_20261223/STOP',
    stage='warm_start_generation_only',evaluation_started=False)
atomic(ops/'manifest.json',manifest)
print(json.dumps(dict(manifest=str(ops/'manifest.json'),weights_verified=True),indent=2))
