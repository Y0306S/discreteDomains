"""Validate all cohort plans and prompt envelopes locally, with no inference or SQL."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'code'))
sys.path.insert(0, str(HERE))
from common import QUERY_SOURCE, digest
from batch import batch_messages
from protocol import validate_query_plan
from query_prompt_rules import POLICY_VERSION, POLICY_SHA256


def main():
    sys.path.insert(0, str(QUERY_SOURCE/'code'))
    import run_query_ceb_baselines as query
    native=QUERY_SOURCE/'native'
    query.native_path(native)
    from workload.workloads import get_workload_set
    from codec.codec import AliasesCodec
    from transformers import AutoTokenizer
    recipe=json.loads((ROOT/'recipe.json').read_text())
    tokenizer=AutoTokenizer.from_pretrained(recipe['query']['base'],
        trust_remote_code=True,local_files_only=True)
    records=[]
    for task in recipe['query']['test']:
        sql=query.sql_path(native,task)
        definition=get_workload_set('CEB_3K').extract_query(sql.read_text(),task)
        codec=AliasesCodec(definition.all_tables)
        initial=json.loads((ROOT/'initializations'/(task+'.json')).read_text())['rows']
        for row in initial:
            validate_query_plan(row['configuration']['plan'],definition,codec)
        context=dict(task_id=task,domain='postgres_query_plan_optimization',sql=sql.read_text(),
            sql_sha256=digest(sql),query_tables=definition.query_tables,
            table_symbols={str(i):t for i,t in enumerate(definition.all_tables)},
            objective=dict(name='uncensored PostgreSQL runtime',unit='seconds',direction='minimize'),
            configuration_schema=dict(plan='integer list; each join is [left_table_symbol,left_alias,right_table_symbol,right_alias,operator]'),
            constraints=dict(operators={'1':'NestLoop','2':'HashJoin','3':'MergeJoin'},
                preserve='all query tables, aliases, predicates and SQL semantics',
                canonical_alias_codec=True,implicit_repair_allowed=False))
        # Exercise both the first request and a full recent window plus rejection context.
        cases=[]
        for ongoing in (False, True):
            rows=initial[-32:] if ongoing else []
            accepted=[dict(answer=dict(next_configuration=r['configuration'])) for r in initial[:9]] if ongoing else []
            errors=[dict(configuration=r['configuration'],error='Invalid canonical query configuration')
                    for r in initial[-10:]] if ongoing else []
            window=32
            while True:
                messages=batch_messages(context,initial,rows,750,1 if ongoing else 10,
                                        accepted,errors,window,10)
                tokens=len(tokenizer(tokenizer.apply_chat_template(messages,tokenize=False,
                    add_generation_prompt=True,enable_thinking=False))['input_ids'])
                if tokens<=recipe['batch_policy']['max_input_tokens']:break
                if window<=1:raise ValueError(f'{task}: required context exceeds envelope ({tokens})')
                window=max(1,window//2)
            rules=json.loads(messages[1]['content'])['query_plan_rules']
            assert all(len(r['configuration']['plan'])==rules['required_plan_integers'] for r in initial)
            cases.append(dict(ongoing=ongoing,tokens=tokens,recent_window=window))
        records.append(dict(task=task,initial_plans_checked=len(initial),cases=cases))
    result=dict(policy=POLICY_VERSION,policy_sha256=POLICY_SHA256,
        tasks=len(records),initial_plans_checked=sum(r['initial_plans_checked'] for r in records),
        max_input_tokens=max(c['tokens'] for r in records for c in r['cases']),
        inference_or_oracle_calls=0,records=records)
    (HERE/'envelope_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':main()
