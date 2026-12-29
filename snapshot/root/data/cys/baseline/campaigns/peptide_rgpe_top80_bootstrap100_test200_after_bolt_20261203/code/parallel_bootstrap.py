"""Parallel execution of the upstream bootstrap formula; identical fold RNG order.

Leave-one-out means reuse one covariance factorization with guarded direct
folds and an original-code fallback. Bootstrap comparisons and dilution remain
unchanged. Constructor RNG draws retain their original order.
The dilution/weight reduction below is copied verbatim from pinned upstream.
"""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from rgpe.utils import get_gaussian_process
from rgpe.methods.rgpe import roll_col
from analytic_loo import guarded_means


def compute_rank_weights(train_x, train_y, base_models, target_model, num_samples,
                         sampling_mode, weight_dilution_strategy,
                         number_of_function_evaluations, rng, alpha=0.0, workers=4,
                         diagnostics=None, timings=None):
    if sampling_mode != 'bootstrap':
        raise ValueError('Parallel path supports the pinned bootstrap recipe only')
    workers = max(1, int(workers))
    n = len(train_y)
    def source_mean(model):
        return model.predict(train_x)[0].flatten()
    def fit_fold(item):
        i, model = item
        keep = np.arange(n) != i
        model._train(X=train_x[keep], y=train_y[keep], do_optimize=False)
        return model.predict(train_x[i:i+1])[0][0][0]
    def fold_models():
        # Construct on the calling thread, preserving target_model.rng draws.
        for i in range(n):
            yield i, get_gaussian_process(configspace=target_model.configspace,
                bounds=target_model.bounds, types=target_model.types,
                rng=target_model.rng, kernel=target_model.kernel)
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        tick = time.monotonic()
        predictions = list(pool.map(source_mean, base_models))
        source_seconds = time.monotonic()-tick
        loo_prediction, loo_info = guarded_means(
            train_x, np.asarray(train_y).reshape(-1), target_model,
            fold_models, fit_fold, pool)
        predictions.append(loo_prediction)
        predictions = np.array(predictions)
        bootstrap_indices = rng.choice(predictions.shape[1],
            size=(num_samples, predictions.shape[1]), replace=True)
        bootstrap_targets = train_y[bootstrap_indices].reshape((num_samples, n))
        def rank_model(i):
            prediction = predictions[i, bootstrap_indices]
            loss = np.zeros(num_samples)
            right = prediction if i < len(base_models) else bootstrap_targets
            for j in range(n):
                loss += np.sum((roll_col(prediction, j) < right)
                    ^ (roll_col(bootstrap_targets, j) < bootstrap_targets), axis=1)
            return loss
        tick = time.monotonic()
        ranking_losses = np.array(list(pool.map(rank_model, range(len(base_models)+1))))
        if timings is not None:
            timings.update(source_mean_seconds=source_seconds, loo=loo_info,
                           pairwise_ranking_seconds=time.monotonic()-tick)


    if diagnostics is not None:
        diagnostics.update(predictions=predictions.copy(),
            bootstrap_indices=bootstrap_indices.copy(), ranking_losses=ranking_losses.copy())

    if isinstance(weight_dilution_strategy, int):
        weight_dilution_percentile_target = weight_dilution_strategy
        weight_dilution_percentile_base = 50
    elif weight_dilution_strategy is None or weight_dilution_strategy in ['probabilistic', 'probabilistic-ld']:
        pass
    else:
        raise ValueError(weight_dilution_strategy)

    ranking_loss = np.array(ranking_losses)

    # perform model pruning
    p_drop = []
    if weight_dilution_strategy in ['probabilistic', 'probabilistic-ld']:
        for i in range(len(base_models)):
            better_than_target = np.sum(ranking_loss[i, :] < ranking_loss[-1, :])
            worse_than_target = np.sum(ranking_loss[i, :] >= ranking_loss[-1, :])
            correction_term = alpha * (better_than_target + worse_than_target)
            proba_keep = better_than_target / (better_than_target + worse_than_target + correction_term)
            if weight_dilution_strategy == 'probabilistic-ld':
                proba_keep = proba_keep * (1 - len(train_x) / float(number_of_function_evaluations))
            proba_drop = 1 - proba_keep
            p_drop.append(proba_drop)
            r = rng.rand()
            if r < proba_drop:
                ranking_loss[i, :] = np.max(ranking_loss) * 2 + 1
    elif weight_dilution_strategy is not None:
        # Use the original strategy as described in v1: https://arxiv.org/pdf/1802.02219v1.pdf
        percentile_base = np.percentile(ranking_loss[: -1, :], weight_dilution_percentile_base, axis=1)
        percentile_target = np.percentile(ranking_loss[-1, :], weight_dilution_percentile_target)
        for i in range(len(base_models)):
            if percentile_base[i] >= percentile_target:
                ranking_loss[i, :] = np.max(ranking_loss) * 2 + 1

    # compute best model (minimum ranking loss) for each sample
    # this differs from v1, where the weight is given only to the target model in case of a tie.
    # Here, we distribute the weight fairly among all participants of the tie.
    minima = np.min(ranking_loss, axis=0)
    assert len(minima) == num_samples
    best_models = np.zeros(len(base_models) + 1)
    for i, minimum in enumerate(minima):
        minimum_locations = ranking_loss[:, i] == minimum
        sample_from = np.where(minimum_locations)[0]

        for sample in sample_from:
            best_models[sample] += 1. / len(sample_from)

    # compute proportion of samples for which each model is best
    rank_weights = best_models / num_samples
    return rank_weights, p_drop
