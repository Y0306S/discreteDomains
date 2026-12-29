"""Exact TaskSet Optuna conversion helpers from the active domain adapter."""
from typing import Any,Dict,Optional
from ConfigSpace import Configuration,ConfigurationSpace
from ConfigSpace.hyperparameters import CategoricalHyperparameter,UniformFloatHyperparameter,UniformIntegerHyperparameter
def _suggest_hp_optuna(trial, hp) -> Any:
    name = hp.name
    if isinstance(hp, UniformFloatHyperparameter):
        return trial.suggest_float(name, float(hp.lower), float(hp.upper), log=bool(getattr(hp, "log", False)))
    if isinstance(hp, UniformIntegerHyperparameter):
        return trial.suggest_int(name, int(hp.lower), int(hp.upper))
    if isinstance(hp, CategoricalHyperparameter):
        return trial.suggest_categorical(name, list(hp.choices))
    return hp.default_value

def _cash_parent_name(cs: ConfigurationSpace) -> Optional[str]:
    names = {hp.name for hp in cs.get_hyperparameters()}
    for candidate in ("optimizer_family", "algorithm"):
        if candidate in names:
            return candidate
    return None

def _conditions_satisfied(cs: ConfigurationSpace, hp_name: str, values: Dict[str, Any]) -> bool:
    try:
        conditions = cs.get_parent_conditions_of(hp_name)
    except Exception:
        return True
    for condition in conditions:
        parent = getattr(condition, "parent", None)
        parent_name = getattr(parent, "name", None)
        if parent_name is None or parent_name not in values:
            return False
        actual = values[parent_name]
        class_name = condition.__class__.__name__
        if "InCondition" in class_name:
            if actual not in getattr(condition, "values", []):
                return False
        elif "NotEqualsCondition" in class_name:
            if actual == getattr(condition, "value", None):
                return False
        else:
            expected = getattr(condition, "value", None)
            if expected is not None and actual != expected:
                return False
    return True

def _suggest_optuna(trial, cs: ConfigurationSpace) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    parent = _cash_parent_name(cs)
    if parent:
        hp = cs.get_hyperparameter(parent)
        values[parent] = _suggest_hp_optuna(trial, hp)
        family = values[parent]
        hps = list(cs.get_hyperparameters())
        for _ in range(3):
            changed = False
            for hp in hps:
                name = hp.name
                if name in values:
                    continue
                if ":" in name and family is not None and not name.startswith(f"{family}:"):
                    continue
                if not _conditions_satisfied(cs, name, values):
                    continue
                values[name] = _suggest_hp_optuna(trial, hp)
                changed = True
            if not changed:
                break
        try:
            cfg = Configuration(cs, values=values)
            return dict(cfg.get_dictionary())
        except Exception:
            return values
    for hp in cs.get_hyperparameters():
        values[hp.name] = _suggest_hp_optuna(trial, hp)
    return values

def _optuna_distributions(cs: ConfigurationSpace) -> Dict[str, Any]:
    import optuna

    dists: Dict[str, Any] = {}
    for hp in cs.get_hyperparameters():
        name = hp.name
        if isinstance(hp, UniformFloatHyperparameter):
            dists[name] = optuna.distributions.FloatDistribution(
                float(hp.lower), float(hp.upper), log=bool(getattr(hp, "log", False))
            )
        elif isinstance(hp, UniformIntegerHyperparameter):
            dists[name] = optuna.distributions.IntDistribution(int(hp.lower), int(hp.upper))
        elif isinstance(hp, CategoricalHyperparameter):
            dists[name] = optuna.distributions.CategoricalDistribution(list(hp.choices))
    return dists

def _cfg_for_optuna(cs: ConfigurationSpace, raw: Dict[str, Any]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for hp in cs.get_hyperparameters():
        name = hp.name
        if name in raw and raw[name] is not None:
            val = raw[name]
        else:
            val = hp.default_value
        if isinstance(hp, UniformFloatHyperparameter):
            val = float(min(float(hp.upper), max(float(hp.lower), float(val))))
        elif isinstance(hp, UniformIntegerHyperparameter):
            val = int(min(int(hp.upper), max(int(hp.lower), int(val))))
        params[name] = val
    return params

def _optuna_trial_params_and_dists(cs: ConfigurationSpace, raw: Dict[str, Any]) -> tuple:
    """Active params only (CASH / nested TPE). Filling inactive defaults poisons TPE."""
    dists_all = _optuna_distributions(cs)
    parent = _cash_parent_name(cs)
    raw = dict(raw or {})
    if not parent:
        params = _cfg_for_optuna(cs, raw)
        dists = {k: dists_all[k] for k in params if k in dists_all}
        return params, dists
    family = raw.get(parent)
    params: Dict[str, Any] = {}
    if family is not None:
        params[parent] = family
    prefix = f"{family}:" if family is not None else ""
    for key, val in raw.items():
        if key == parent:
            continue
        if prefix and not str(key).startswith(prefix):
            continue
        if key in dists_all:
            params[key] = val
    dists = {k: dists_all[k] for k in params if k in dists_all}
    return params, dists
