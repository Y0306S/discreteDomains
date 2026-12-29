#!/usr/bin/env python3
"""Export cumulative online-BOLT SFT data from an explicitly selected task prefix."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

OUT = Path('/root/data/cys/baseline/campaigns/bolt_online_cumulative50_qwen35_20261222')
QUERY = Path('/root/data/cys/baseline/campaigns/query_bolt_authorvae_test200_total800_after_rgpe_20261202')
PEPTIDE = Path('/root/data/cys/baseline/campaigns/peptide_bolt_warm250_test200_total4000_20261207')
ORDER = Path('/root/reports/bolt_online50_plan_20261222/proposed_task_order.json')


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def query_messages(task, description, plan):
    system = ('You optimize PostgreSQL query join plans using measured runtime in seconds, lower is better. '
              'Return exactly one compact JSON object {"plan":[integers]}. No predictions, prose, markdown, or latent vectors. '
              'Respect the supplied SQL and all table aliases. Use exactly N-1 component merges for N aliases. '
              'Each group is [left_table_id,left_alias,right_table_id,right_alias,operator]; table IDs are zero based, '
              'aliases are one based. Each operand identifies the component containing that alias. Merge two different '
              'components. Operators: 1=NestLoop, 2=HashJoin, 3=MergeJoin.')
    user = canonical({'current_task': description, 'instruction': 'Return a fast feasible join plan for this SQL.'})
    return [{'role':'system','content':system}, {'role':'user','content':user},
            {'role':'assistant','content':canonical({'plan':plan})}]


def peptide_messages(task, reference, sequence):
    import difflib
    context = dict(task_id=task, domain='antimicrobial_peptide_optimization', reference_sequence=reference,
        objective=dict(name='APEX bacteria_0 predicted mean MIC', direction='minimize'),
        constraints=dict(maximum_length=30, alphabet='ACDEFGHIKLMNPQRSTVWY', maximum_cysteine_count=1,
          minimum_reference_similarity=0.75,
          similarity_definition='(len(reference) - Levenshtein_distance(sequence, reference)) / len(reference)'))
    system = ('You recommend antimicrobial peptide sequences. Return only one JSON object with exactly the key '
              'sequence, whose value is one amino-acid string.')
    prompt = ('Recommend one promising feasible peptide sequence for this task.\n' + canonical(context) +
              '\nReturn {"sequence":"AMINO_ACID_STRING"}. Do not return latent vectors, scores, explanations, or markdown.')
    return [{'role':'system','content':system}, {'role':'user','content':prompt},
            {'role':'assistant','content':canonical({'sequence':sequence})}]


def export(round_number: int):
    if round_number not in (1, 2, 3, 4):
        raise ValueError('round must be 1..4')
    order = json.loads(ORDER.read_text())['domains']
    tasks = {d: [t for group in order[d]['cohorts'][:round_number] for t in group]
             for d in ('query', 'peptide')}

    # Import the pinned query-description implementation used by the source SFT format.
    import sys
    qcode = Path('/root/data/cys/baseline/campaigns/query_our_fsbo_vae80_test200_20261117/code')
    sys.path.insert(0, str(qcode))
    import query_data

    output = {'round':round_number, 'models':{}, 'domains':{}}
    for domain, task_ids in tasks.items():
        examples, provenance = [], []
        for task in task_ids:
            if domain == 'query':
                source = QUERY/'runs'/task/'complete.json'
                payload = json.loads(source.read_text())
                if (payload.get('status') != 'complete' or payload.get('warm_observations') != 50
                    or payload.get('bolt_evaluations') != 750 or len(payload.get('rows', [])) != 800):
                    raise ValueError('Query receipt budget/status mismatch: '+task)
                rows = [r for r in payload['rows'] if r.get('first_occurrence') and r.get('feasible')
                        and not r.get('censored') and isinstance(r.get('runtime'), (int,float))]
                rows.sort(key=lambda r:(r['runtime'], r['observation_index']))
                chosen, seen = [], set()
                for row in rows:
                    key = canonical(row['plan'])
                    if key in seen: continue
                    seen.add(key); chosen.append(row)
                    if len(chosen) == 10: break
                if len(chosen) != 10:
                    raise ValueError('Fewer than ten distinct uncensored feasible plans: '+task)
                desc = query_data.task_description(task)
                for rank, row in enumerate(chosen, 1):
                    example = {'messages':query_messages(task, desc, row['plan'])}
                    examples.append(example)
                    provenance.append({'example_index':len(examples)-1, 'task_id':task, 'rank':rank,
                        'objective_runtime_seconds':float(row['runtime']), 'observation_index':row['observation_index'],
                        'source_phase':row.get('source_phase'), 'source_path':str(source), 'source_sha256':sha(source),
                        'labels_censored':False, 'labels_feasible':True})
            else:
                source = PEPTIDE/'runs'/(task+'.tar.gz')
                with tarfile.open(source, 'r:gz') as archive:
                    raw = archive.extractfile('history.json').read()
                payload = json.loads(raw)
                if payload.get('status') != 'complete' or payload.get('total_unique_configurations') != 4000:
                    raise ValueError('Peptide receipt budget/status mismatch: '+task)
                rows = payload['observations']
                reference = payload['reference']
                seen, candidates = set(), []
                for idx, row in enumerate(rows):
                    sequence = row.get('sequence'); score = row.get('score'); mic = row.get('mic')
                    if not isinstance(sequence,str) or not sequence or sequence in seen: continue
                    seen.add(sequence)
                    if not row.get('feasible') or not isinstance(mic,(int,float)) or not isinstance(score,(int,float)):
                        continue
                    if abs(float(score)+float(mic)) > 1e-4: raise ValueError('Peptide score sign mismatch: '+task)
                    if len(sequence)>30 or any(c not in 'ACDEFGHIKLMNPQRSTVWY' for c in sequence) or sequence.count('C')>1:
                        continue
                    candidates.append((float(mic),idx,sequence,row))
                candidates.sort(key=lambda x:(x[0],x[1]))
                chosen = candidates[:10]
                if len(chosen) != 10: raise ValueError('Fewer than ten valid peptide labels: '+task)
                for rank,(mic,idx,sequence,row) in enumerate(chosen,1):
                    example={'messages':peptide_messages(task,reference,sequence)}
                    examples.append(example)
                    provenance.append({'example_index':len(examples)-1,'task_id':task,'rank':rank,
                        'objective_mic':mic,'observation_index':idx,'source_phase':row.get('phase'),
                        'generation_provenance':row.get('provenance'),'source_path':str(source),
                        'source_archive_sha256':sha(source),'history_sha256':hashlib.sha256(raw).hexdigest(),
                        'labels_feasible':True})
        if len(examples) != 500*round_number or len(provenance) != len(examples):
            raise ValueError(f'{domain} expected {500*round_number} examples, got {len(examples)}')
        dest=OUT/f'round{round_number}'/domain
        dest.mkdir(parents=True,exist_ok=False)
        (dest/'train.jsonl').write_text(''.join(canonical(x)+'\n' for x in examples))
        (dest/'provenance.jsonl').write_text(''.join(canonical(x)+'\n' for x in provenance))
        info={'bolt_query_online_sft' if domain=='query' else 'bolt_peptide_online_sft':
          {'file_name':'train.jsonl','formatting':'sharegpt','columns':{'messages':'messages'},
           'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}}}
        (dest/'dataset_info.json').write_text(json.dumps(info,indent=2)+'\n')
        output['domains'][domain]={'tasks':task_ids,'examples':len(examples),'dataset_dir':str(dest),
          'train_sha256':sha(dest/'train.jsonl'),'provenance_sha256':sha(dest/'provenance.jsonl'),
          'dataset_info_sha256':sha(dest/'dataset_info.json')}
    (OUT/f'round{round_number}'/'manifest.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--round',type=int,required=True)
    export(parser.parse_args().round)
