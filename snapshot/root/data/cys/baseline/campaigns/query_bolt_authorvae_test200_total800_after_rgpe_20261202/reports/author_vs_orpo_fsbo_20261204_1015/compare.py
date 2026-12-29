from pathlib import Path
import json, math, csv, statistics, hashlib
from datetime import datetime, timezone, timedelta
r=Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202')
o=r.parent/'query_our_fsbo_vae80_test200_20261117'
out=Path(__file__).resolve().parent
snapshot=out/'cohort.json'
if snapshot.exists():
    tasks=json.loads(snapshot.read_text())['tasks']
else:
    tasks=sorted(p.parent.name for p in (r/'runs').glob('*/complete.json'))
    snapshot.write_text(json.dumps({'at':datetime.now(timezone.utc).isoformat(),'tasks':tasks},indent=2)+'\n')
def best(rows):
    return min(float(v['runtime']) for v in rows if not v['censored'])
rows=[]
for task in tasks:
    ap=r/'runs'/task/'complete.json'
    op=o/'orpo_batch10/runs'/task/'complete.json'
    a=json.loads(ap.read_text()); f=json.loads(op.read_text())
    assert a['status']==f['status']=='complete'
    assert len(a['rows'])==len(f['rows'])==800
    assert [(v['plan'],v['runtime'],v['censored']) for v in a['rows'][:30]]==[(v['plan'],v['runtime'],v['censored']) for v in f['rows'][:30]]
    av,fv=best(a['rows']),best(f['rows'])
    winner='tie' if math.isclose(av,fv,rel_tol=1e-9,abs_tol=1e-12) else 'orpo_fsbo' if fv<av else 'author_bolt'
    rows.append(dict(task=task,orpo_fsbo_seconds=fv,author_bolt_seconds=av,orpo_over_author=fv/av,orpo_runtime_reduction_percent=100*(1-fv/av),winner=winner,orpo_initial30_seconds=best(f['rows'][:30]),author_initial50_seconds=best(a['rows'][:50]),orpo_sha256=hashlib.sha256(op.read_bytes()).hexdigest(),author_sha256=hashlib.sha256(ap.read_bytes()).hexdigest()))
n=len(rows);w=sum(x['winner']=='orpo_fsbo' for x in rows);l=sum(x['winner']=='author_bolt' for x in rows);t=n-w-l
sf=sum(x['orpo_fsbo_seconds'] for x in rows);sa=sum(x['author_bolt_seconds'] for x in rows)
gm=math.exp(statistics.mean(math.log(x['orpo_over_author']) for x in rows))
report=dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(),cohort='Currently completed author-checkpoint BOLT queries; fixed IDs in cohort.json; completion-selected partial sample',tasks=n,orpo_fsbo_wins=w,author_bolt_wins=l,ties=t,orpo_summed_best_seconds=sf,author_summed_best_seconds=sa,orpo_mean_best_seconds=sf/n,author_mean_best_seconds=sa/n,orpo_sum_runtime_reduction_percent=100*(1-sf/sa),geometric_mean_orpo_over_author=gm,orpo_geometric_runtime_reduction_percent=100*(1-gm),geometric_speedup_author_over_orpo=1/gm,median_orpo_over_author=statistics.median(x['orpo_over_author'] for x in rows),orpo_average_rank=(w+2*l+1.5*t)/n,author_average_rank=(2*w+l+1.5*t)/n,protocol={'orpo_fsbo':'30 shared warm observations + 770 optimization evaluations; trained ORPO + FSBO with VAE80; batch10; rl_enabled=false','author_bolt':'same first30 warm measurements + 20 additional warm observations + 750 BOLT evaluations; author VAE; batch10'},limitations=['Partial cohort selected by completion; not all200 queries','Different initialization allocation and execution/storage conditions; not an isolated algorithm or checkpoint effect','Runtime is best measured SQL execution latency, not optimization wall-clock duration'],rows=rows)
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
with (out/'per_query.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
print('LARGEST_ORPO_ADVANTAGES',json.dumps(sorted(rows,key=lambda x:x['orpo_over_author'])[:4],indent=2))
print('LARGEST_BOLT_ADVANTAGES',json.dumps(sorted(rows,key=lambda x:x['orpo_over_author'],reverse=True)[:3],indent=2))
