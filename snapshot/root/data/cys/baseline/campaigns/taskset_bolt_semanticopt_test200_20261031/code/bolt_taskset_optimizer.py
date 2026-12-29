"""TaskSet conditional-space adapter for ML BOLT's 10 + 90 LOLBO loop."""
import base64
import hashlib
import pickle
from dataclasses import asdict

import optuna
from ConfigSpace import Configuration
from mindware.domains.dlhpo.taskset_lolbo import TaskSetLOLBOSampler
from taskset_optuna import _optuna_distributions, _optuna_trial_params_and_dists, _suggest_optuna


class BOLTTaskSetOptimizer:
    def __init__(self, space, starts, recorder, seed=1):
        if len(starts) != 10:
            raise ValueError('BOLT requires exactly ten newly generated starts')
        self.space, self.starts, self._record_decision = space, starts, recorder
        self.space.seed(seed)
        sampler = TaskSetLOLBOSampler(space, _optuna_distributions(space), seed=seed,
            n_init=10, bsz=10, learning_rte=.01, init_n_epochs=20, num_update_epochs=2, device='cpu')
        self.study = optuna.create_study(direction='minimize', sampler=sampler)
        self.trial_cnt = 0

    def state(self):
        # Trusted campaign-local checkpoint, never deserialize user/model output.
        # Includes in-memory Optuna storage, GP/MLL, queued batch and every RNG.
        blob = pickle.dumps((self.study, self.space), protocol=5)
        return dict(trial_cnt=self.trial_cnt, checkpoint=base64.b64encode(blob).decode(),
                    sha256=hashlib.sha256(blob).hexdigest())

    def restore(self, saved):
        blob = base64.b64decode(saved['checkpoint'], validate=True)
        if hashlib.sha256(blob).hexdigest() != saved['sha256']:
            raise ValueError('BOLT checkpoint digest mismatch')
        self.study, self.space = pickle.loads(blob)
        self.trial_cnt = saved['trial_cnt']
        ids = sorted(t.user_attrs['evaluation_id'] for t in self.study.get_trials(deepcopy=False)
                     if 'evaluation_id' in t.user_attrs)
        if ids != list(range(self.trial_cnt)):
            raise ValueError('BOLT study and evaluation ledger disagree')

    def _suggest(self):
        if self.trial_cnt < 10:
            row = self.starts[self.trial_cnt]
            self._record_decision(dict(stage='learned_initialization', generation=row))
            return dict(config=row['config'], phase='learned_initialization', trial_id=None,
                        supplier='bolt_model')
        for retry in range(4):
            trial = self.study.ask()
            try:
                values = _suggest_optuna(trial, self.space)
                config = dict(Configuration(self.space, values=values))
            except (ValueError, KeyError, TypeError) as exc:
                trial.set_user_attr('rejection_reason', 'invalid_configspace_combination')
                self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                self._record_decision(dict(stage='invalid_bo_proposal', params=trial.params,
                                           error=str(exc), optuna_trial=trial.number))
                continue
            sampler = self.study.sampler
            supplier = 'lolbo' if sampler._model is not None else 'lolbo_startup_random'
            self._record_decision(dict(stage='bo_proposal', config=config, supplier=supplier,
                invalid_retries=retry, diagnostics=sampler.diagnostics(),
                trust_region=asdict(sampler._tr_state) if sampler._tr_state else None,
                queued_candidates=list(sampler._pending)))
            return dict(config=config, phase='bo', trial_id=trial._trial_id, supplier=supplier)
        config = dict(self.space.sample_configuration())
        self._record_decision(dict(stage='bo_recovery', config=config, invalid_retries=4))
        return dict(config=config, phase='bo', trial_id=None, supplier='lolbo_invalid_random_fallback')

    def observe(self, proposal, result):
        state = {'success': optuna.trial.TrialState.COMPLETE,
                 'timeout': optuna.trial.TrialState.PRUNED,
                 'failure': optuna.trial.TrialState.FAIL}[result['status']]
        objective = result['objective'] if state == optuna.trial.TrialState.COMPLETE else None
        config = dict(Configuration(self.space, values=proposal['config']))
        params, dists = _optuna_trial_params_and_dists(self.space, config)
        attrs = dict(evaluation_id=self.trial_cnt, phase=proposal['phase'], supplier=proposal['supplier'])
        trial = optuna.trial.Trial(self.study, proposal['trial_id']) if proposal['trial_id'] is not None else None
        if trial is not None:
            if set(trial.params) != set(params) or dict(Configuration(self.space, values={**config, **trial.params})) != config:
                trial.set_user_attr('rejection_reason', 'evaluated_configuration_mismatch')
                self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
                trial = None
        if trial is None:
            self.study.add_trial(optuna.trial.create_trial(params=params, distributions=dists,
                state=state, value=objective, user_attrs=attrs))
        else:
            for key, value in attrs.items():
                trial.set_user_attr(key, value)
            self.study.tell(trial, objective, state=state)
        self.trial_cnt += 1
        self._record_decision(dict(stage='bo_observation', **attrs, config=config,
                                   optuna_state=state.name, objective=objective))
