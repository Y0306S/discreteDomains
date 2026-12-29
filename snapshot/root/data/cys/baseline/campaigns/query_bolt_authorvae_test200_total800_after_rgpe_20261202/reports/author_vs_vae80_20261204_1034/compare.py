from pathlib import Path
import json,hashlib,math,statistics,csv,datetime
r=Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202')
out=Path(__file__).resolve().parent
cfg=json.loads((r/'recipe.json').read_text())
cohort=out/'cohort.json'
if cohort.exists():tasks=json.loads(cohort.read_text())['tasks']
else:
 tasks=[t for t in cfg['tasks'] if (r/'runs'/t/'complete.json').exists()]
 cohort.write_text(json.dumps(dict(at=datetime.datetime.now().astimezone().isoformat(),tasks=tasks),indent=2)+'\n')
rows=[]
for t in tasks:
 ap=r/'runs'/t/'complete.json';a=json.loads(ap.read_text());ref=cfg['comparison']['reference_results'][t];bp=Path(ref['completion_path']);raw=bp.read_bytes();assert hashlib.sha256(raw).hexdigest()==ref['sha256'];b=json.loads(raw)
 assert a['status']==b['status']=='complete'
 assert len(a['rows'])==len(b['rows'])==800
 assert a['identity']['vae_sha256']==cfg['vae_sha256']
 assert [(v['plan'],v['runtime'],v['censored']) for v in a['rows'][:30]]==[(v['plan'],v['runtime'],v['censored']) for v in b['rows'][:30]]
 def best(rs):return min(float(v['runtime']) for v in rs if not v['censored'])
 av,bv=best(a['rows']),best(b['rows']);ratio=av/bv
 winner='tie' if math.isclose(av,bv,rel_tol=1e-9,abs_tol=1e-12) else 'author' if av<bv else 'vae80'
 pool=sorted(float(v['runtime']) for h in [a['rows'],b['rows']] for v in h if not v['censored']);lo=pool[0];hi=pool[len(pool)-math.floor(.2*len(pool))-1]
 def score(v):return max(0,min(1,(hi-v)/(hi-lo))) if hi>lo else 1
 rows.append(dict(task=t,author_seconds=av,vae80_seconds=bv,author_over_vae80=ratio,winner=winner,author_normalized_score=score(av),vae80_normalized_score=score(bv),normalization_lower=lo,normalization_upper=hi,author_sha256=hashlib.sha256(ap.read_bytes()).hexdigest(),vae80_sha256=ref['sha256']))
n=len(rows);w=sum(x['winner']=='author' for x in rows);l=sum(x['winner']=='vae80' for x in rows);tie=n-w-l
sa=sum(x['author_seconds'] for x in rows);sb=sum(x['vae80_seconds'] for x in rows);gm=math.exp(statistics.mean(math.log(x['author_over_vae80']) for x in rows));na=statistics.mean(x['author_normalized_score'] for x in rows);nb=statistics.mean(x['vae80_normalized_score'] for x in rows)
report=dict(at=datetime.datetime.now().astimezone().isoformat(),tasks=n,total_tasks=200,cohort='All author-checkpoint queries complete at snapshot; same queries and800observations for historicalVAE80; completion-selected until200',author_wins=w,vae80_wins=l,ties=tie,author_summed_best_seconds=sa,vae80_summed_best_seconds=sb,author_mean_best_seconds=sa/n,vae80_mean_best_seconds=sb/n,author_summed_runtime_change_percent=100*(sa/sb-1),geometric_mean_author_over_vae80=gm,author_geometric_runtime_change_percent=100*(gm-1),median_author_over_vae80=statistics.median(x['author_over_vae80'] for x in rows),author_average_rank=(w+2*l+1.5*tie)/n,vae80_average_rank=(2*w+l+1.5*tie)/n,author_mean_normalized_score=na,vae80_mean_normalized_score=nb,author_normalized_score_gap_percentage_points=100*(na-nb),normalization='Per-query pooled minmax across both800-slot histories; slowestfloor20% excluded only for upperbound; lower=pooledmin; average clippedscore equally across matchedqueries',interpretation=cfg['comparison']['interpretation'],limitations=['Historical control ran at different times/hardware/storage contention','One run per method and query; no causal isolation of VAE effects','Best-plan SQL latency, not optimization wall time'],rows=rows)
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
with (out/'per_query.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))
