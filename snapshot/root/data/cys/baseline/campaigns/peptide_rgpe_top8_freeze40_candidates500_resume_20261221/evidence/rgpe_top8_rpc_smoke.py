import hashlib,json,sqlite3,sys,urllib.request,time
from pathlib import Path
import numpy as np
ROOT=Path('/root/data/cys/baseline/campaigns/peptide_rgpe_top8_freeze40_candidates500_resume_20261221')
sys.path.insert(0,'/root/data/logs/peptide_bo_release_20261027_v5')
from mindware.domains.protein.peptide_rpc import dumps,loads
initial=np.load(str(ROOT/'prefilter/pep_104/initialization.npz'))
# A single known initialization sequence, outside campaign accounting, validates
# APEX compatibility and cross-service durable retry deduplication.
value=dict(op='oracle',sequences=[str(initial['sequences'][0])],nonce=700003,identity='preflight:'+hashlib.sha256((ROOT/'rgpe/recipe.json').read_bytes()).hexdigest())
payload=dumps(value);key=hashlib.sha256(payload).hexdigest()
def call(port):
 req=urllib.request.Request('http://127.0.0.1:%d/rpc'%port,data=payload,headers={'X-Request-ID':key,'Content-Type':'application/octet-stream'})
 with urllib.request.urlopen(req,timeout=600) as r:reply=loads(r.read())
 assert not reply.get('error'),reply
 return reply
before=[]
for port in (22960,22961):
 with urllib.request.urlopen('http://127.0.0.1:%d/health'%port) as r:before.append(json.load(r)['oracle_calls'])
a=call(22960);b=call(22961)
assert a==b and np.allclose(a['scores'],initial['scores'][:1],rtol=1e-4,atol=1e-4), (a,initial['scores'][:1])
after=[]
for port in (22960,22961):
 with urllib.request.urlopen('http://127.0.0.1:%d/health'%port) as r:after.append(json.load(r)['oracle_calls'])
assert sum(after)-sum(before)==0 and sum(after)==1
with sqlite3.connect(str(ROOT/'oracle_receipts/requests.sqlite')) as db:
 row=db.execute('SELECT status,payload FROM requests WHERE key=?',(key,)).fetchone()
 assert row[0]=='complete' and loads(row[1])==a
report=dict(passed=True,cross_service_oracle_deduplication=True,oracle_calls=1,
 request_sha256=key,known_initialization_score_match=True,persisted_complete_receipt=True,
 excluded_from_campaign_evaluation_counts=True, maximum_absolute_score_difference=float(np.max(np.abs(np.asarray(a['scores'])-initial['scores'][:1]))), numeric_tolerance_source='/root/reports/peptide_train800_test200_audit_20261027/test200_rescore_report.json')
(ROOT/'evidence/live_oracle_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
