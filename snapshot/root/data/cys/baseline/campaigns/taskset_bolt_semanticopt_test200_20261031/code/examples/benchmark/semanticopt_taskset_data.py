"""Pinned TaskSet histories, effective configurations, and SemanticOpt messages."""

import hashlib
import json
from pathlib import Path
import tarfile

from ConfigSpace import Configuration

from examples.benchmark import semanticopt_ml_sft as ml
from mindware.components.optimizers.transfer_hpo.protocol import sha256_file
from mindware.components.optimizers.transfer_hpo.schema import cs_from_spec, configspace_spec, schema_spec

CAMPAIGN = Path('/root/data/logs/taskset_major_families_cpu_20260929')
SPLIT = CAMPAIGN / 'split.json'
SPLIT_SHA256 = '4cf49ac352313823e8e356809fd987d22723d55ab868faaee79e531ae55401ef'
CORPUS = Path('/root/data/logs/taskset_transfer_train838_20261002/corpus')
HISTORIES = Path('/root/data/logs/taskset_corpus_train_1000s_100t')
BOLT_DATA = Path('/root/data/cys/llmoptimizer_benchmark/benchmark_data/bolt_taskset_top10_train838_v4')
NESTEROV = 'nadamw_grid:use_nesterov'
LEGACY = CAMPAIGN / 'runtime_template/task_set/optimizers/nadamw.py'
LEGACY_SHA256 = '3be1e62ad74a73f678b14eb3df70c33669c4d4c3b6e81402d8edddf7225f343e'
METRIC = 'min_normalized_valid_outer'
PROTOCOL = dict(training_steps=1000, eval_every_n=1000, num_replicas=1)
SYSTEM = ml.SYSTEM.replace('for tabular machine learning',
                           'for TaskSet training and synthetic optimization tasks')


def load_assets():
    split = json.loads(SPLIT.read_text())
    if (sha256_file(SPLIT) != SPLIT_SHA256 or len(set(split['train'])) != 838
            or len(set(split['test'])) != 210 or set(split['train']) & set(split['test'])):
        raise ValueError('TaskSet split changed')
    manifest = json.loads((CORPUS / 'manifest.json').read_text())
    if (manifest['status'] != 'complete' or manifest['split_sha256'] != SPLIT_SHA256
            or manifest['protocol'] != PROTOCOL or manifest['objective_metric'] != METRIC):
        raise ValueError('TaskSet corpus contract changed')
    if sha256_file(CORPUS / 'tasks.json') != manifest['files']['tasks.json']:
        raise ValueError('TaskSet source inventory changed')
    records = json.loads((CORPUS / 'tasks.json').read_text())
    inventory = {r['task_id']: r for r in records}
    if len(records) != 838 or set(inventory) != set(split['train']):
        raise ValueError('Only the complete disjoint train838 corpus is allowed')
    bolt = json.loads((BOLT_DATA / 'manifest.json').read_text())
    schemas_path = BOLT_DATA / 'schemas.json'
    if (sha256_file(schemas_path) != bolt['files']['schemas.json']
            or sha256_file(LEGACY) != LEGACY_SHA256):
        raise ValueError('Historical effective ConfigSpace or Nesterov behavior changed')
    schemas = json.loads(schemas_path.read_text())
    source_cs = cs_from_spec(schemas[bolt['source_schema_fingerprint']])
    cs = cs_from_spec(schemas[bolt['effective_schema_fingerprint']])
    specs, context_hashes = {}, {}
    pinned = json.loads((CAMPAIGN / 'source_hashes.json').read_text())
    for path in sorted((CAMPAIGN / 'task_definitions').glob('*.json')):
        checksum = sha256_file(path)
        if pinned[str(path.relative_to(CAMPAIGN))] != checksum:
            raise ValueError('Frozen task description changed: ' + str(path))
        context_hashes[path.name] = checksum
        for task, (spec, family) in json.loads(path.read_text()).items():
            specs[task] = dict(task_id=task, task_family=family, task_spec=spec)
    if not set(inventory) <= set(specs):
        raise ValueError('Training task description missing')
    return dict(split=split, inventory=inventory, source_cs=source_cs, cs=cs, specs=specs,
        identity=dict(split_sha256=SPLIT_SHA256, corpus_sha256=sha256_file(CORPUS / 'manifest.json'),
            inventory_sha256=manifest['files']['tasks.json'], schemas_sha256=sha256_file(schemas_path),
            historical_optimizer_sha256=LEGACY_SHA256, context_sha256=context_hashes,
            objective_metric=METRIC, protocol=PROTOCOL,
            effective_configuration_policy='only map ignored historical Nesterov to false'))


def read_observations(task, assets):
    if task not in assets['inventory']:
        raise ValueError('Task is outside train838')
    path = HISTORIES / task / 'tpe/seed1/history.json'
    if path.exists():
        raw = path.read_bytes()
    else:
        packed = path.parent.with_name('seed1.tar.gz')
        with tarfile.open(packed, 'r|gz') as archive:
            for member in archive:
                if member.name == 'run/history.json':
                    raw = archive.extractfile(member).read()
                    break
            else:
                raise ValueError('Archived source history missing')
    if hashlib.sha256(raw).hexdigest() != assets['inventory'][task]['source_sha256']:
        raise ValueError('Training source changed: ' + task)
    history = json.loads(raw)
    if (history['task_id'] != task or history['meta_info']['optimizer'] != 'tpe'
            or history['meta_info']['seed'] != 1 or len(history['observations']) != 100):
        raise ValueError('Expected a pinned 100-attempt TaskSet TPE history')
    return history['observations']


def validate_observations(observations, assets):
    recorded, adjustments = [], []
    for index, obs in enumerate(observations):
        original = dict(obs['config'])
        cfg = Configuration(assets['source_cs'], values=original)
        assets['source_cs'].check_configuration(cfg)
        if ml.canonical(dict(cfg)) != ml.canonical(original):
            raise ValueError('Cannot default or repair a scored historical configuration')
        effective = dict(original)
        if effective['optimizer_family'] == 'nadamw_grid':
            effective[NESTEROV] = False
        cfg = Configuration(assets['cs'], values=effective)
        assets['cs'].check_configuration(cfg)
        if ml.canonical(dict(cfg)) != ml.canonical(effective):
            raise ValueError('Effective configuration changed unexpectedly')
        if effective != original:
            adjustments.append(dict(observation_index=index, parameter=NESTEROV,
                recorded_value=original[NESTEROV], effective_value=False,
                original_configuration=original, reason='legacy_factory_ignored_use_nesterov'))
        state = obs.get('trial_state')
        if type(state) is not int or state not in (0, 1, 2, 3):
            raise ValueError('Unknown historical trial state')
        entry = dict(configuration=effective, status='success' if state == 0 else 'failure')
        if state == 0:
            scores = obs['objectives']
            if not isinstance(scores, list) or len(scores) != 1:
                raise ValueError('Expected one normalized validation loss')
            ml.number(scores[0], 'recorded normalized objective', 0, 1)
            entry['objective'] = scores[0]
            info = obs.get('extra_info', {}).get('info', {})
            if (info.get('protocol') != PROTOCOL or info.get('objective_metric') != METRIC
                    or info.get('oracle') != 'train_inner'):
                raise ValueError('Historical evaluation policy changed')
        recorded.append(entry)
    return recorded, adjustments


def validate_annotation(row, observations, recorded):
    warmup, steps = row['initial_observations'], row['steps']
    if (type(warmup) is not int or not 5 <= warmup < len(observations)
            or len(steps) != len(observations) - warmup):
        raise ValueError('Use every decision after five sampled initial observations')
    if row['objective_scale'] != METRIC or not row['teacher']['causal_prefix_only']:
        raise ValueError('Teacher must predict the minimizing objective from prior trials only')
    answers = []
    for index, step in enumerate(steps, warmup):
        if (step['observation_index'] != index
                or step['prefix_sha256'] != ml.history_prefix_digest(observations[:index])):
            raise ValueError('Prediction prefix includes the wrong observations')
        answer = dict(next_configuration=recorded[index]['configuration'],
            mean=ml.sig4(ml.number(step['mean'], 'mean', 0, 1)),
            std=ml.sig4(ml.number(step['std'], 'std', 0)))
        prior_failure = any(o['trial_state'] != 0 for o in observations[:index])
        if prior_failure:
            answer['failure_probability'] = ml.sig4(ml.number(
                step.get('failure_probability'), 'failure_probability', 0, 1))
        elif 'failure_probability' in step:
            raise ValueError('Cannot predict failure before observing one')
        answers.append(answer)
    return answers


def trajectory_messages(row, observations, assets):
    recorded, _ = validate_observations(observations, assets)
    answers = validate_annotation(row, observations, recorded)
    warmup = row['initial_observations']
    spec = configspace_spec(assets['cs'])
    context = dict(task_profile=assets['specs'][row['task_id']],
        objective=dict(name=METRIC, direction='minimize', bounds=[0, 1],
            meaning='0 reaches the fixed reference; 1 gives no improvement over initialization'),
        protocol={**PROTOCOL, 'validation_measurement_steps': [0, 1000]},
        total_evaluations_including_initial_observations=len(observations),
        ConfigSpace=dict(hyperparameters=schema_spec(assets['cs']),
                        conditions=spec['conditions'], forbiddens=spec['forbiddens']),
        parameter_notes=[
            'Choose optimizer_family and only that family\'s active parameters; use exact JSON names and types.',
            '_inv stores 1 minus the decoded parameter; output the encoded key.',
            '_is_zero and _is_one override the decoded numeric value; the paired bounded numeric field remains required.',
            'Nesterov is disabled in this historical evaluator; nadamw_grid:use_nesterov must be false.',
            'NAdamW schedule fractions use a 10000-step horizon; evaluation still stops at 1000 steps.'],
        initial_evaluations=[{**r, **({'objective': ml.sig4(r['objective'])} if r['status'] == 'success' else {})}
                             for r in recorded[:warmup]])
    messages = [dict(role='system', content=SYSTEM),
                dict(role='user', content=ml.canonical(context) + '\nOutput the next configuration.')]
    for index, answer in enumerate(answers, warmup):
        messages.append(dict(role='assistant', content=ml.canonical(answer)))
        feedback = dict(evaluation=index + 1, status=recorded[index]['status'])
        if recorded[index]['status'] == 'success':
            feedback['objective'] = ml.sig4(recorded[index]['objective'])
        suffix = '\nOutput the next configuration.' if index + 1 < len(recorded) else '\nEvaluation budget exhausted.'
        messages.append(dict(role='user', content=ml.canonical(feedback) + suffix))
    return messages
