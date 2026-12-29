import optuna

from mindware.components.optimizers.pt4opt_optuna_optimizer import PT4OptOptunaOptimizer


class TPEOptimizer(PT4OptOptunaOptimizer):
    optimizer_label = "tpe"

    def _build_sampler(self):
        params = dict(self.optimizer_params)
        params.setdefault("seed", self.seed)
        return optuna.samplers.TPESampler(**params)
