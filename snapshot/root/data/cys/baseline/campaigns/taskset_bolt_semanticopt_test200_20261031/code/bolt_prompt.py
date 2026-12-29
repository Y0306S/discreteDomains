import json
from mindware.components.optimizers.transfer_hpo.schema import configspace_spec,schema_spec
METRIC="min_normalized_valid_outer"
SYSTEM = (
    'You are an automated hyperparameter tuning agent for TaskSet training and synthetic optimization tasks. '
    'Recommend an optimizer family and its hyperparameters to minimize normalized validation loss. '
    'Return only a JSON object.'
)

SCHEDULE_HORIZON = 10000

PARAMETER_NOTES = [
    '- A condition with type EQ means equality: child is active only when parent equals value. '
    'For example, nadamw_grid:* fields are active only when optimizer_family equals nadamw_grid.',
    '- Use numeric JSON values for UniformFloatHyperparameter, literal JSON choices for '
    'CategoricalHyperparameter, and the fixed value for Constant. Booleans are true/false, not strings.',
    '- lower and upper are inclusive bounds. log=true describes the sampling scale: output the '
    'actual positive value, not its logarithm. q=null means no quantization; default_value is a '
    'valid fallback, not a required recommendation.',
    '- <name>_inv stores 1 - <name> (for example beta1 = 1 - beta1_inv). '
    'Return the encoded _inv key, not an additional decoded key.',
    '- <name>_is_zero=true overrides the decoded value to 0; <name>_is_one=true overrides it to 1. '
    'The paired numeric field is still active and must be included with a value inside its own bounds. '
    'When the flag is false, the numeric field supplies the value.',
    '- The nadamw_grid fractions refer to a 10000-step learning-rate schedule. '
    'Warmup lasts min(warmup_fraction, constant_fraction) * 10000 steps; '
    'cosine decay starts at constant_fraction * 10000. Only the first 1000 steps are evaluated.',
]

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def build_messages(task_id, task, cs, config):
    """The same context produces ten independent single-configuration targets."""
    spec = configspace_spec(cs)
    space = dict(hyperparameters=schema_spec(cs), conditions=spec['conditions'], forbiddens=spec['forbiddens'])
    profile = dict(task_id=task_id, task_family=task['task_family'], task_spec=task['spec'])
    prompt = (
        'Recommend one optimizer configuration for the following TaskSet optimization task.\n'
        f'Task profile: {canonical(profile)}\n'
        'The task profile is fixed context, not part of the optimizer configuration. '
        'It may describe a neural-network task or a synthetic optimization problem.\n'
        'Optimization: Choose optimizer_family and the hyperparameters of that family (CASH).\n'
        'Nesterov momentum is disabled: when optimizer_family is nadamw_grid, '
        'include nadamw_grid:use_nesterov with the JSON boolean value false.\n'
        'Evaluation budget: 1000 training steps; 1 replica. '
        'VALID_OUTER is measured at initialization (step 0) and step 1000.\n'
        f'Learning-rate schedule horizon: {SCHEDULE_HORIZON} steps for nadamw_grid; '
        'the evaluation stops after the first 1000 steps without rescaling that schedule.\n'
        f'Objective: Minimize normalized validation loss ({METRIC}); lower is better. '
        'The score is the minimum normalized VALID_OUTER loss across the recorded measurements. '
        'Normalization uses the fixed task reference loss and initialization loss, clipped to [0, 1]; '
        '1 means no improvement over initialization, and 0 means reaching or beating the reference.\n'
        'ConfigSpace search space:\n' + json.dumps(space, indent=2, allow_nan=False) + '\n'
        'Parameter encoding notes:\n' + '\n'.join(PARAMETER_NOTES) + '\n'
        'Return one JSON object using the exact hyperparameter names and JSON value types above. '
        'Include optimizer_family and all active hyperparameters and constants, omit inactive hyperparameters, '
        'and obey the bounds, choices, quantization, conditions and forbidden combinations. '
        'Do not include explanations, scores or markdown.'
    )
    return [dict(role='system', content=SYSTEM), dict(role='user', content=prompt),
            dict(role='assistant', content=canonical(config))]
