"""Explicit AliasesCodec instructions; descriptive only, never plan repair."""
import hashlib
import json


POLICY_VERSION = 'query_aliases_explicit_v2_20261229'
RULES = {
    'encoding': 'Flatten all groups into ONE integer array. Each group is '
                '[left_table_symbol,left_alias,right_table_symbol,right_alias,operator]. '
                'No nesting, strings, floats, booleans or extra values.',
    'symbols': 'Table IDs are zero-based from table_symbols, NOT query_tables positions. '
               'Alias IDs start at 1 for each table. Use ONLY allowed_table_alias_pairs.',
    'operators': {'1': 'NestLoop', '2': 'HashJoin', '3': 'MergeJoin'},
    'components': 'Initially each allowed pair is a singleton component. Process groups '
                  'in array order; each must merge TWO DIFFERENT current components. '
                  'Operands reference components, not fresh copies of tables. '
                  'Never merge a component with itself.',
    'canonical_representatives': 'Each singleton represents itself. A join must use the '
                  'LEFT component representative then the RIGHT component representative. '
                  'The merged component inherits the LEFT representative. Other members '
                  'are invalid representatives. Preserve left/right orientation and operator.',
    'completion': 'N occurrences require exactly N-1 joins and 5*(N-1) integers. End '
                  'with ONE component and every allowed pair exactly once as a leaf. '
                  'Reusing a representative across groups adds no leaves. Independent '
                  'branches may be built in either order; children precede parents.',
    'semantics': 'Change only join order/operators; preserve SQL tables, aliases, '
                 'predicates and semantics. No padding, truncation, ID remapping, '
                 'missing-table completion or other implicit repair is allowed.',
    'novelty': 'Exclude evaluated/accepted plans and within-batch duplicates. '
               'Observed plans are encoding examples, not new proposals.',
    'check_before_output': 'Check length, allowed pairs, operators, representatives and '
               'final single component internally. Output ONLY the requested numbered '
               'JSON object; stop after its final key.',
}
POLICY_SHA256 = hashlib.sha256(json.dumps(
    {'version': POLICY_VERSION, 'rules': RULES}, sort_keys=True,
    separators=(',', ':')).encode()).hexdigest()


def enrich_query_context(context):
    """Derive task-specific counts from the same table occurrence definition as validation."""
    names = {name: int(symbol) for symbol, name in context['table_symbols'].items()}
    pairs = sorted([names[table], alias]
                   for table, count in context['query_tables']
                   for alias in range(1, count + 1))
    if len(pairs) < 2:
        raise ValueError('Query join-plan prompt requires at least two table occurrences')
    return dict(context, query_plan_rules=dict(
        version=POLICY_VERSION, policy_sha256=POLICY_SHA256,
        table_occurrences=len(pairs), required_join_groups=len(pairs)-1,
        required_plan_integers=5*(len(pairs)-1),
        allowed_table_alias_pairs=pairs, **RULES))


def request_prompt_policy(request):
    """Identify actual durable messages, including legacy requests replayed after rollout."""
    for message in request['messages']:
        if message['role'] == 'user':
            content = json.loads(message['content'])
            rules = content.get('query_plan_rules', {})
            return dict(query_prompt_policy=rules.get('version', 'legacy_implicit_v1'),
                        query_prompt_policy_sha256=rules.get('policy_sha256'))
    raise ValueError('Query batch request has no user prompt')
