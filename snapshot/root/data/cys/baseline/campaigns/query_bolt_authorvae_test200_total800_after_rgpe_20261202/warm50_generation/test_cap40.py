"""Offline integration checks: capped sampling, resumable random fill, all200 tasks."""
import json
from pathlib import Path
import shutil
import tempfile
import time
import generate as g


def main():
    g.forbid_database_connections()
    pool=g.inputs()
    original_root=g.ROOT
    with tempfile.TemporaryDirectory(prefix='query_warm40_check_') as tmp:
        g.ROOT=Path(tmp)
        (g.ROOT/'runs').mkdir()
        amendment=g.ROOT/'amendments/cap40_randomfill_20261202'
        amendment.mkdir(parents=True)
        shutil.copy2(original_root/'amendments/cap40_randomfill_20261202/policy.json',amendment/'policy.json')
        shutil.copy2(original_root/'recipe.json',g.ROOT/'recipe.json')
        task=g.CFG['tasks'][0]
        calls=[]
        def reply(url,body,timeout):
            calls.append(body['request_id'])
            # Every answer is an observed duplicate: all40must be rejected.
            return dict(identity=body['identity'],request_id=body['request_id'],
                text=json.dumps({'plan':pool[task][0]['plan']}))
        g.http_json=reply
        g.generate_task(task,'offline://no-sql',pool)
        assert len(calls)==40
        root,seen,accepted,rejected,attempt=g.load_task(task,pool)
        assert len(accepted)==20 and len(rejected)==40 and attempt==40
        assert all(row['source']=='random_valid_fallback' for row in accepted)
        before=(root/'accepted.json').read_bytes()
        g.generate_task(task,'offline://no-sql',pool)
        assert len(calls)==40 and (root/'accepted.json').read_bytes()==before
        # Zero inference cap in this isolated test exercises fallback feasibility
        # on every held-out SQL graph, without touching live run artifacts.
        g.CFG['maximum_attempts_per_task']=0
        for t in g.CFG['tasks'][1:]:
            g.generate_task(t,'offline://no-sql',pool)
        output=g.verify_output(pool)
        assert len(output['tasks'])==200 and output['random_fallback_plans']==4000
        assert output['model_plans']==0 and output['sql_evaluations']==0
        assert len(calls)==40
        record=dict(passed=True,tasks=200,random_plans_validated=4000,
            inference_calls_for_cap_test=40,resume_additional_calls=0,
            tests=['exact40attempt_cap','duplicate_rejection','20unique_random_fill',
                'fallback_resume_idempotent','all200_SQL_graphs','full_output_provenance_validation'],
            sql_evaluations=0,at=time.time())
    g.atomic(original_root/'amendments/cap40_randomfill_20261202/test_result.json',record)
    print(json.dumps(record),flush=True)


if __name__=='__main__':
    main()
