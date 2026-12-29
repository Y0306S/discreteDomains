"""Snapshot immutable SQL receipts for a boundary restart without rescoring."""
from pathlib import Path
import json,hashlib,time,sys
R=Path(__file__).resolve().parents[2];OP=Path(__file__).resolve().parent
rows={}
for p in (R/'query/random_initialization').glob('*/item*.json'):
 rows[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
for p in (R/'query/group1/runs').glob('*/event*.item*.pkl'):
 rows[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
for p in (R/'query/group1/runs').glob('*/event*.oracle.pkl'):
 rows[str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest()
if len(sys.argv)>1 and sys.argv[1]=='before':
 p=OP/'sql_receipts_before.json';assert not p.exists();p.write_text(json.dumps(dict(at=time.time(),receipts=rows),indent=2)+'\n')
 print(json.dumps(dict(before_receipts=len(rows))))
else:
 before=json.loads((OP/'sql_receipts_before.json').read_text())['receipts'];assert all(rows.get(k)==v for k,v in before.items())
 p=OP/'sql_receipts_preserved.json';p.write_text(json.dumps(dict(passed=True,at=time.time(),preserved=len(before),now=len(rows)),indent=2)+'\n')
 print(json.dumps(dict(preserved=len(before),now=len(rows))))
