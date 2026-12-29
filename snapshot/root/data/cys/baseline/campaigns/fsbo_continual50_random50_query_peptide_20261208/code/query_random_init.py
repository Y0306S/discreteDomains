"""Fixed random-plan pools shared by later methods; never replay ambiguous SQL."""
import hashlib
import json
import random
import time
from pathlib import Path
from common import ROOT, read, sha, atomic


def prepare():
    """Pin all 200 x 50 plans before any timing results can influence selection."""
    from query_fsbo_eval import query
    from query_plan_codec import canonical_context
    import sys
    cfg=read(ROOT/'config.json');spec=cfg['domains']['query'];native=Path(spec['native'])
    sys.path.insert(0,str(native))
    from codec.codec import AliasesCodec
    from workload.workloads import get_workload_set
    from random_plans import query_proposal
    pools={}
    for task in sum(spec['groups'],[]):
        context,canonical,crossjoin=canonical_context(native,task)
        definition=get_workload_set('CEB_3K').extract_query(query.sql_path(native,task).read_text(),task)
        codec=AliasesCodec(context.all_tables)
        seed=int.from_bytes(hashlib.sha256(('query-random50-v1:123:'+task).encode()).digest()[:8],'big')
        rng=random.Random(seed);seen=set();rows=[]
        for draw in range(100000):
            plan=canonical(query_proposal(definition,codec,rng)['plan']);key=tuple(plan)
            if key in seen or crossjoin(plan):continue
            assert canonical(plan)==plan
            rows.append(dict(plan=plan,random_draw=draw+1));seen.add(key)
            if len(rows)==50:break
        if len(rows)!=50:raise RuntimeError('Cannot generate 50 unique connected plans: '+task)
        pools[task]=dict(task=task,seed=seed,plans=rows,sql_sha256=sha(query.sql_path(native,task)),
            policy='random_connected_join_tree_uniform_pairs_orientation_operator_v1')
    out=ROOT/'query'/'initialization.json'
    if out.exists() and read(out):assert read(out)==pools
    else:atomic(out,pools)
    print(json.dumps(dict(tasks=len(pools),plans=sum(len(v['plans']) for v in pools.values()),sha256=sha(out))))


def recover_receipt(directory,identity):
    unknown=directory/'oracle_unknown.json'
    if not unknown.exists():return
    marker=read(unknown)
    if marker['identity']!=identity:raise RuntimeError('Random initialization identity mismatch')
    receipt=directory/('item%02d.json'%marker['index'])
    if not receipt.exists():raise RuntimeError('Unresolved initialization SQL outcome; audit required')
    row=read(receipt)
    if row['identity']!=identity or row['plan']!=marker['plan']:raise RuntimeError('Initialization SQL receipt mismatch')
    unknown.unlink()


def ensure(task,oracle,stopping):
    pool=read(ROOT/'query'/'initialization.json')[task]
    directory=ROOT/'query'/'random_initialization'/task;directory.mkdir(parents=True,exist_ok=True)
    override=read(ROOT/'config.json').get('query_initialization_overrides',{}).get(task,{})
    timeout=float(override.get('statement_timeout_seconds',50.))
    assert timeout in (50.,100.)
    identity=dict(task=task,pool_sha256=sha(ROOT/'query'/'initialization.json'),sql_sha256=pool['sql_sha256'],
        statement_timeout_seconds=timeout,initial_resource_penalty_seconds=100.,random_seed=pool['seed'],
        measurement_environment='private_ram_postgresql16_fsbo_continual50_20261208')
    if override:
        identity.update(measurement_attempt=override['measurement_attempt'],
            superseded_receipts=override['superseded_receipts'])
    out=directory/'complete.json'
    if out.exists():
        value=read(out);assert value['identity']==identity
        assert len(value['rows'])==len({tuple(x['plan']) for x in value['rows']})==50
        return value
    recover_receipt(directory,identity)
    rows=[]
    for index,candidate in enumerate(pool['plans']):
        receipt=directory/('item%02d.json'%index)
        if receipt.exists():row=read(receipt)
        else:
            if stopping():
                atomic(directory/'status.json',dict(task=task,status='paused',scored=len(rows),at=time.time()))
                return None
            atomic(directory/'oracle_unknown.json',dict(identity=identity,index=index,plan=candidate['plan'],started=time.time()))
            result=oracle(candidate['plan'],timeout)
            row=dict(identity=identity,plan=candidate['plan'],score=-float(result['runtime']),runtime=float(result['runtime']),
                censored=bool(result['censored']),feasible=not result['censored'],phase='initialization',cached=True,
                measurement=result,provenance=dict(source='fixed_random_connected_plan',seed=pool['seed'],draw=candidate['random_draw'],
                    index=index,sql_measured_once=True),measured_at=time.time())
            atomic(receipt,row)
            (directory/'oracle_unknown.json').unlink()
        assert row['identity']==identity and row['plan']==candidate['plan']
        rows.append(row)
        atomic(directory/'status.json',dict(task=task,status='initializing',scored=len(rows),at=time.time()))
    # Preserve every draw, including censored ones. Never replace a slow sample
    # or cherry-pick only quick plans for the initial pool.
    if not any(x['feasible'] for x in rows):raise RuntimeError('All 50 random initial plans censored; review required: '+task)
    value=dict(identity=identity,rows=rows,source=str(directory),seed=pool['seed'],count=50,complete_at=time.time(),
        receipt_hashes={('item%02d.json'%i):sha(directory/('item%02d.json'%i)) for i in range(50)})
    atomic(out,value)
    atomic(directory/'status.json',dict(task=task,status='complete',scored=50,at=time.time()))
    return value

if __name__=='__main__':prepare()
