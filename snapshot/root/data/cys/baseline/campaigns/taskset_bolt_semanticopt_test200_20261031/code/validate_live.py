"""Measured prelaunch probes, isolated from the benchmark result ledgers."""
import copy
import json
import os
from pathlib import Path
import time

from campaign_io import TaskStore,canonical
from run_taskset_semanticopt import context_for,run_bounded,settle_task

ROOT=Path(__file__).resolve().parents[1]


def main():
    os.sched_setaffinity(0,{55})
    os.environ.update(ML_QWEN_POOL_CONFIG=str(ROOT/'services/pool.json'),CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ML_RUN_ID='prelaunch_validation',SEMANTICOPT_HOST='LLMOptimizer2')
    import torch
    from hf_qwen_client import HuggingFaceQwenClient
    from mindware.components.optimizers.strict_recommendation import GPTConfigurationExtractor,StrictRecommendationResolver
    from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec
    from semanticopt_taskset_optimizer import SemanticOptOptimizer
    settings=json.loads((ROOT/'settings.json').read_text())
    tasks=sorted(json.loads((ROOT/'assets/tasks.json').read_text()),key=lambda t:t['historical_mean_seconds'])
    space=cs_from_spec(json.loads((ROOT/'assets/schema.json').read_text()))
    task=tasks[0]['task_id']
    path=ROOT/'evidence/live_semantic.sqlite'
    store=TaskStore(path,{'task':task,'probe':'five_initial_plus_two_candidate'})
    torch.manual_seed(1)
    os.environ['ML_QWEN_REQUEST_NAMESPACE']=str(path)
    client=HuggingFaceQwenClient(settings['model_identity']['base'],settings['model_identity']['adapter'],temperature=1,max_new_tokens=2048)
    extractor=GPTConfigurationExtractor(max_tokens=2048,timeout=60,max_calls=100,budget_path=ROOT/'evidence/live_extractor.json')
    resolver=StrictRecommendationResolver(space,extractor,default_on_error=True)
    decisions=[]
    optimizer=SemanticOptOptimizer(space,client,resolver,context_for(ROOT,task,space,settings),lambda row:optimizer._decisions.append(copy.deepcopy(row)))
    optimizer._decisions=[]

    def evaluate(config,checkpoint,task_id=task,dbpath=path):
        request=dict(campaign=str(ROOT),database=str(dbpath),task_id=task_id,configuration=config,
                     threads=1,scratch_root=settings['scratch_root'])
        result=run_bounded([settings['worker_python'],'-B',str(ROOT/'code/evaluate_taskset.py')],request,2400,checkpoint)
        print(canonical(dict(event='measured_evaluation',task=task_id,status=result['status'],objective=result.get('objective'),elapsed=result['elapsed_seconds'])),flush=True)
        return result

    settle_task(store,optimizer,client,extractor,evaluate,6)
    rows=store.rows()
    if len(rows)!=6 or not all(r['status']=='success' for r in rows):
        raise RuntimeError('Real six-round SemanticOPT probe did not complete successfully')
    # A representative heavy-family evaluation checks the same isolated CPU path.
    heavy=next(t for t in tasks if t['level']=='heavy')['task_id']
    heavy_path=ROOT/'evidence/live_heavy.sqlite'
    hs=TaskStore(heavy_path,dict(task=heavy,probe='cpu_heavy_default'))
    result=hs.get('evaluation_result')
    if result is None:
        if hs.get('evaluation_started'): raise RuntimeError('Unknown heavy probe outcome; inspect it')
        result=evaluate(dict(space.get_default_configuration()),hs,heavy,heavy_path)
    hs.close()
    if result['status']!='success': raise RuntimeError('Heavy CPU oracle probe failed: '+canonical(result))
    # Exercise an actual late-round full conversation, without truncation or an oracle call.
    longopt=SemanticOptOptimizer(space,client,resolver,context_for(ROOT,task,space,settings),lambda _:None)
    longopt.semantic_history=[copy.deepcopy(r) for r in optimizer.semantic_history[:5]]
    # The largest active family gives a conservative legal late-history probe.
    largest=dict(optimizer_family='nadamw_grid', **{hp.name:hp.default_value
        for hp in space.get_hyperparameters() if hp.name.startswith('nadamw_grid:')})
    configs=[copy.deepcopy(largest) for _ in range(95)]
    for i,config in enumerate(configs):
        longopt.semantic_history.append(dict(configuration=config,proposal=dict(next_configuration=config,mean=.5,std=.1),status='success',objective=.5))
    longopt.trial_cnt=100
    text=client.complete_messages(longopt._messages(),use_s1b_template=False)
    late=dict(client.last_generation)
    # Verify broker replay from the same pre-request RNG state using a second client call.
    state=client.inference_state()
    messages=[dict(role='system',content='Return only a JSON object.'),dict(role='user',content='Return {"probe":1}.')]
    raw=client.complete_messages(messages,use_s1b_template=False)
    request=copy.deepcopy(client.last_generation)
    client.restore_inference_state(state)
    again=client.complete_messages(messages,use_s1b_template=False)
    assert raw==again and client.last_generation.get('replayed')
    evidence=dict(status='passed',six_round_task=task,six_round_successes=6,heavy_task=heavy,
        heavy_objective=result['objective'],late_conversation={k:v for k,v in late.items() if k not in ('text','cuda_rng')},
        broker_replay=True,extractor_calls=extractor.calls,completed=time.time())
    (ROOT/'evidence/live_validation.json').write_text(json.dumps(evidence,indent=2))
    print(canonical(evidence),flush=True)
    store.close()


if __name__=='__main__':main()
