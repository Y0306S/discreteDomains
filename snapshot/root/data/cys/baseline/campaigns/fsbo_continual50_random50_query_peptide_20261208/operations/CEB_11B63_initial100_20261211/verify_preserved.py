from pathlib import Path
import hashlib,json,time
r=Path(__file__).resolve().parents[2];op=Path(__file__).parent
before=json.loads((op/'preserved_hashes.json').read_text())
for name,expected in before.items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==expected,name
old=op/'initialization_attempt1_50s';rows=[json.loads(p.read_text()) for p in sorted(old.glob('item*.json'))]
pool=json.loads((r/'query/initialization.json').read_text())['CEB_11B63']
assert len(rows)==50 and [x['plan'] for x in rows]==[x['plan'] for x in pool['plans']]
assert all(x['censored'] and x['identity']['statement_timeout_seconds']==50. for x in rows)
result=dict(passed=True,at=time.time(),unchanged_files=len(before),completed_tasks_untouched=49,archived_original_rows=50,archived_plan_identity_matches=True)
(op/'preserved_validation.json').write_text(json.dumps(result,indent=2)+chr(10));print(json.dumps(result))
