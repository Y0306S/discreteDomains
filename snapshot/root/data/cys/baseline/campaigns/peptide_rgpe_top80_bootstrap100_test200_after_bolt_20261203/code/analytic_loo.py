"""Fixed-kernel SMAC leave-one-out means from one covariance factorization.

Use the kernel supplied to upstream's fold constructor, not gp.kernel_: those
are distinct objects in this SMAC version. Fold-specific response normalization
cancels algebraically except for the empirical mean. Never change kernel noise.
"""
import copy
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpocon


def factorized_means(x, y, target):
    if len(y) < 2 or not target.normalize_y or np.any(np.asarray(target.types) != 0):
        raise ValueError('Analytic LOO requires normalized continuous scalar GP')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite LOO input')
    kernel = copy.deepcopy(target.kernel)
    covariance = kernel(x)
    factor, lower = cho_factor(covariance, lower=True, check_finite=True)
    reciprocal_condition, code = dpocon(factor, np.linalg.norm(covariance, 1), uplo='L')
    if code != 0 or reciprocal_condition < 1e-14:
        raise np.linalg.LinAlgError('LOO covariance is too ill-conditioned')
    inverse = cho_solve((factor, lower), np.eye(len(y)), check_finite=False)
    diagonal = inverse.diagonal()
    if not np.isfinite(inverse).all() or np.any(diagonal <= 0):
        raise np.linalg.LinAlgError('Invalid inverse diagonal')
    # Center before multiplication to reduce cancellation. Each omitted fold
    # has its own empirical mean; its standard deviation cancels on unscaling.
    center = float(np.mean(y))
    centered = y-center
    fold_center = (np.sum(centered)-centered)/(len(y)-1)
    # Solve these vectors directly. Multiplying an explicit inverse by y loses
    # substantial precision when duplicate coordinates make it ill-conditioned.
    solved = cho_solve((factor, lower), np.column_stack((centered, np.ones(len(y)))),
                       check_finite=False)
    prediction = y-(solved[:, 0]-fold_center*solved[:, 1])/diagonal
    if not np.isfinite(prediction).all():
        raise np.linalg.LinAlgError('Nonfinite analytic LOO prediction')
    return prediction, float(reciprocal_condition)


def guarded_means(x, y, target, fold_models, fit_fold, pool):
    """Preserve every constructor RNG draw and directly refit sensitive folds.

    Near target-value comparison boundaries, use the original fold prediction.
    Also check four distributed folds on every call. Failure restores constructor
    RNG and runs the previous implementation without changing its model/noise.
    """
    started = time.monotonic()
    rng_state = target.rng.get_state()
    n = len(y)
    info = dict(implementation='analytic-fixed-kernel-loo-v1', folds=n,
                direct_folds=0, fallback_reason=None)
    try:
        prediction, condition = factorized_means(x, y, target)
        info['reciprocal_condition'] = condition
        # The direct solves above avoid inverse-times-vector cancellation.
        # Keep a margin well above the measured FP64 error; validate it against
        # original fits on every call and revert the entire LOO stage on failure.
        tolerance = 2e-12*max(1., float(np.max(np.abs(y))))
        ordered = np.sort(y)
        positions = np.searchsorted(ordered, prediction)
        left = ordered[np.maximum(0, positions-1)]
        right = ordered[np.minimum(n-1, positions)]
        near = np.minimum(np.abs(prediction-left), np.abs(prediction-right)) <= tolerance
        checks = {0, n//3, 2*n//3, n-1}
        # Never retain all directly trained folds: each owns an N*N Cholesky
        # matrix. Limit live models to a single worker-sized batch.
        from itertools import islice
        models = ((i, model) for i, model in fold_models() if near[i] or i in checks)
        direct_count = 0
        while True:
            batch = list(islice(models, pool._max_workers))
            if not batch:
                break
            direct = list(pool.map(fit_fold, batch))
            for (i, _), original in zip(batch, direct):
                if abs(original-prediction[i]) > tolerance:
                    raise np.linalg.LinAlgError('Analytic LOO failed direct fold check')
                if not near[i] and np.any((original < y) != (prediction[i] < y)):
                    raise np.linalg.LinAlgError('Analytic LOO changed a guarded comparison')
                prediction[i] = original
            direct_count += len(batch)
        info.update(direct_folds=direct_count, boundary_folds=int(near.sum()))
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        target.rng.set_state(rng_state)
        prediction = []
        from itertools import islice
        folds = iter(fold_models())
        while True:
            batch = list(islice(folds, pool._max_workers))
            if not batch:
                break
            prediction.extend(pool.map(fit_fold, batch))
        prediction = np.asarray(prediction)
        info.update(implementation='original-loo-fallback', direct_folds=n,
                    fallback_reason=str(error))
    info['seconds'] = time.monotonic()-started
    return prediction, info
