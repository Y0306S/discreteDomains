import json

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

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

