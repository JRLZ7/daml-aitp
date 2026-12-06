"""Small fitting-only temperature and model-weight corrections for probability ensembles."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax

from .category_voting import weighted_probabilities


def temperature_probabilities(arrays, temperatures):
    values = np.asarray(arrays, dtype=np.float64)
    temperatures = np.asarray(temperatures, dtype=np.float64)
    if (values.ndim != 3 or temperatures.shape != (values.shape[0],) or
            not np.isfinite(values).all() or (values < 0).any() or
            not np.allclose(values.sum(2), 1., rtol=0, atol=1e-5) or
            not np.isfinite(temperatures).all() or (temperatures <= 0).any()):
        raise ValueError('Invalid temperature probability inputs')
    return softmax(np.log(np.clip(values, 1e-15, 1.))/temperatures[:, None, None], axis=2)


def nll(probabilities, targets):
    return float(-np.log(np.clip(probabilities[np.arange(len(targets)), targets], 1e-300, 1.)).mean())


def scaled_weights(weights, log_factors):
    values = np.asarray(weights)*np.exp(np.asarray(log_factors))[:, None]
    return values/values.sum(0, keepdims=True)


def fit_calibration(oof, targets, weights):
    """Accept fitting rows only; this function has no main-validation arguments."""
    values = np.asarray(oof, dtype=np.float64)
    weighted_probabilities(values, weights)  # Check dimensions/distributions.
    if (np.asarray(targets).shape != (values.shape[1],) or
            np.min(targets) < 0 or np.max(targets) >= values.shape[2]):
        raise ValueError('Calibration fitting targets differ')
    temperatures, diagnostics = [], []
    bound = float(np.log(4.))
    for index, member in enumerate(values):
        objective = lambda log_t: nll(temperature_probabilities(member[None], [np.exp(log_t)])[0], targets)
        result = minimize_scalar(objective, bounds=(-bound, bound), method='bounded', options={'xatol': 1e-8})
        if not result.success or not np.isfinite(result.fun):
            raise ValueError('Temperature fitting did not converge')
        temperatures.append(float(np.exp(result.x)))
        diagnostics.append({'member_index': index, 'temperature': temperatures[-1],
                            'original_fitting_nll': nll(member, targets), 'calibrated_fitting_nll': float(result.fun)})
    calibrated = temperature_probabilities(values, temperatures)
    if not np.array_equal(calibrated.argmax(2), values.argmax(2)):
        raise ValueError('Temperature unexpectedly changed member argmax')

    def objective(factors):
        return nll(weighted_probabilities(calibrated, scaled_weights(weights, factors)), targets) + .01*float(np.mean(factors**2))

    result = minimize(objective, np.zeros(len(values)), method='L-BFGS-B', bounds=[(-bound, bound)]*len(values),
                      options={'maxiter': 200, 'ftol': 1e-12, 'gtol': 1e-7})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f'Global probability weights did not converge: {result.message}')
    return {'temperatures': temperatures, 'variants': {'temperature_only': np.asarray(weights).tolist(),
             'temperature_global': scaled_weights(weights, result.x).tolist()},
            'diagnostics': diagnostics, 'global_log_factors': result.x.tolist(),
            'global_optimizer': {'success': bool(result.success), 'iterations': int(result.nit),
                                 'regularized_fitting_objective': float(result.fun), 'message': str(result.message)},
            'scope': 'fitting-only OOF meta-fitting; objective values are not independent CV estimates'}


def calibrated_views(views, temperatures, weights):
    if len(views) == 0:
        raise ValueError('No calibrated views supplied')
    return np.mean([weighted_probabilities(temperature_probabilities(view, temperatures), weights) for view in views], axis=0)
