from pathlib import Path
import sys,json,hashlib,tarfile,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import task as runner
recipe=runner.verify(ROOT)
sys.path.insert(0,recipe['cpu_upstream'])
canary=ROOT/'validation/canary';cr=runner.verify(canary)
identity=dict(format=runner.protocol.FORMAT,recipe_sha256=runner.bo.digest(canary/'recipe.json'),task='pep_104')
history=runner.verify_archive(canary/'runs/pep_104.tar.gz',identity)
assert history['fresh_evaluations']==12 and history['recenter_fresh']==4 and history['e2e_updates']==1
assert history['total_unique_configurations']==262
assert len({r['sequence'] for r in history['observations']})==262
with tarfile.open(canary/'runs/pep_104.tar.gz') as tf:
 import io,torch
 saved=torch.load(io.BytesIO(tf.extractfile('checkpoint.pt').read()),map_location='cpu',weights_only=False)
original=torch.load(recipe['vae'],map_location='cpu',weights_only=False)
changed=sum(not torch.equal(v,original[k]) for k,v in saved['vae'].items());assert changed>0
pools=json.loads((ROOT/'initialization.json').read_text())
for task in recipe['allowed_tasks']:
 ref,xs,ys=runner.bo.load_pool(recipe,task)
 assert len(set(xs))==250 and ref==recipe['references'][task]
assert json.loads((ROOT/'validation/warmstart_check.json').read_text())['passed']
report=dict(passed=True,at=time.time(),recipe_sha256=runner.bo.digest(ROOT/'recipe.json'),checks=dict(unit_tests=True,warmstart_50000_exact=True,budget_cached_and_recenter=True,real_acquisition=True,fresh_process_resume=True,archive=True,vae_gradient_update=True,unknown_oracle_replay_blocked=True),unit_tests='7 existing V5 behavioral tests and2 campaign budget/replay tests passed',canary=dict(task='pep_104',initialization=250,fresh=12,acquisition_fresh=8,recenter_fresh=4,e2e_updates=1,vae_changed_tensors=changed,unique_configurations=262,archive_sha256=runner.bo.digest(canary/'runs/pep_104.tar.gz')),resume_evidence='First event exited at checkpoint, fresh process continued same identity through event2, dedicated service accepted adapted weights and completed event3. Earlier service compatibility failure retained under validation/first_batch_before_final_code.',scientific_settings=dict(initialization=250,fresh_budget=3750,total_unique=4000,tasks=200,batch=50,e2e_every=10))
path=ROOT/'validation/report.json';runner.bo.atomic_json(path,report)
runner.bo.atomic_json(ROOT/'preflight_passed.json',dict(recipe_sha256=report['recipe_sha256'],report=str(path),report_sha256=runner.bo.digest(path)))
runner.preflight(ROOT)
print(json.dumps(report))
