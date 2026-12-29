"""Same target EI, using Cholesky solves rather than skopt's cached inverse."""
import time
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


def marginals(gp, x):
    means, variances = [], []
    # The prediction stage is small. Serial solves avoid nested BLAS runtimes.
    with threadpool_limits(limits=1):
        for start in range(0, len(x), 128):
            batch = x[start:start+128]
            cross = gp.kernel_(batch, gp.X_train_)
            mean = gp.y_train_std_ * cross.dot(gp.alpha_) + gp.y_train_mean_
            solved = solve_triangular(gp.L_, cross.T, lower=True)
            diagonal = gp.kernel_.diag(batch)
            variance = diagonal - np.einsum('ij,ij->j', solved, solved)
            tolerance = 1e-8 * np.maximum(1., np.abs(diagonal))
            if (not np.isfinite(mean).all() or not np.isfinite(variance).all()
                    or np.any(variance < -tolerance)):
                raise ValueError('Invalid Cholesky target marginal predictions')
            means.extend(np.asarray(mean).reshape(-1))
            variances.extend(np.maximum(variance, 0.) * gp.y_train_std_**2)
    return np.asarray(means), np.sqrt(np.asarray(variances))


def shortlist(target, candidates, best_mic, mean, scale, size=200):
    started = time.monotonic()
    x = np.asarray(candidates, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or not 0 < size <= len(x):
        raise ValueError('Invalid screening pool')
    if not np.isfinite(best_mic) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid target output units')
    mu, std = marginals(target.gp, x)
    improvement = (float(best_mic)-mean)/scale-mu
    z = np.divide(improvement, std, out=np.zeros_like(std), where=std>0)
    ei = np.where(std>0, improvement*ndtr(z)+std*np.exp(-z*z/2)/np.sqrt(2*np.pi),
                  np.maximum(improvement, 0.))
    ei = np.maximum(ei, 0.)
    indices = np.lexsort((np.arange(len(x)), -ei))[:size]
    return dict(indices=indices, info=dict(method='target_GP_expected_improvement',
        direction='minimize_MIC', candidates=len(x), shortlisted=size,
        seconds=time.monotonic()-started, best_mic=float(best_mic),
        ei_max=float(ei.max()), ei_min_selected=float(ei[indices].min()),
        source_models_evaluated=0,
        numerical_amendment='cholesky-marginals-v1'))
