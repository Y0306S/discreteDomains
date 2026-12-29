from pathlib import Path
import json,hashlib,math,datetime,csv
r=Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202');cfg=json.loads((r/'recipe.json').read_text());snap=json.loads((r/'operations/worker_isolation_20261203/progress_20261203_0957.json').read_text());cut=snap['status']['at']
completed=[]
for task in cfg['tasks']:
 p=r/'runs'/task/'complete.json'
 if p.exists():completed.append((json.loads(p.read_text())['at'],task))
cohort={task for at,task in sorted(completed)[:19]}
rows=[]
for task in cfg['tasks']:
 if task not in cohort:continue
 p=r/'runs'/task/'complete.json'
 if not p.exists():continue
 a=json.loads(p.read_text())
 # First19byactualcompletiontime fixes the earlier live status sampling race.
 ref=cfg['comparison']['reference_results'][task];bpath=Path(ref['completion_path']);assert hashlib.sha256(bpath.read_bytes()).hexdigest()==ref['sha256'];b=json.loads(bpath.read_text())
 assert len(a['rows'])==len(b['rows'])==800
 assert a['identity']['vae_sha256']==cfg['vae_sha256']
 assert [(v['plan'],v['runtime'],v['censored']) for v in a['rows'][:30]]==[(v['plan'],v['runtime'],v['censored']) for v in b['rows'][:30]]
 def best(rs):return min(v['runtime'] for v in rs if not v['censored'])
 av,bv=best(a['rows']),best(b['rows']);ratio=av/bv
 rows.append(dict(task=task,author_seconds=av,vae80_seconds=bv,author_over_vae80=ratio,author_change_percent=(ratio-1)*100,winner='tie' if math.isclose(av,bv,rel_tol=1e-9,abs_tol=1e-12) else 'author' if av<bv else 'vae80',author_initial50_seconds=best(a['rows'][:50]),vae80_initial30_seconds=best(b['rows'][:30])))
assert len(rows)==19,len(rows)
w=sum(x['winner']=='author' for x in rows);l=sum(x['winner']=='vae80' for x in rows);tie=len(rows)-w-l
sa=sum(x['author_seconds'] for x in rows);sb=sum(x['vae80_seconds'] for x in rows)
sorted_ratios=sorted(x['author_over_vae80'] for x in rows)
report=dict(cohort='First19queries by actual completion timestamp; completion-selected partial cohort',snapshot_cutoff=datetime.datetime.fromtimestamp(cut).astimezone().isoformat(),tasks=len(rows),author_wins=w,vae80_wins=l,ties=tie,author_summed_best_seconds=sa,vae80_summed_best_seconds=sb,summed_runtime_change_percent=(sa/sb-1)*100,geometric_mean_author_over_vae80=math.exp(sum(math.log(x['author_over_vae80']) for x in rows)/len(rows)),median_author_over_vae80=sorted_ratios[len(rows)//2],author_average_rank=(w+2*l+1.5*tie)/len(rows),vae80_average_rank=(2*w+l+1.5*tie)/len(rows),interpretation=cfg['comparison']['interpretation'],rows=rows)
out=r/'reports/author19_vs_vae80_20261203';out.mkdir(parents=True,exist_ok=True)
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
with (out/'per_query.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps(report,indent=2))
