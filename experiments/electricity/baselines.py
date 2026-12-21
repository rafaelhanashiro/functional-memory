"""Seasonal forecasts and pooled direct ridge on exactly the training customers."""
import numpy as np

from experiments.electricity import data


def design(history):
    inputs = history.astype(np.float64)
    mean = inputs.mean(axis=1, keepdims=True)
    return inputs - mean, mean


def fit_ridge(series, context, *, protocol=data.SPLIT_VARIANCE):
    """Same sampling distribution as the neural comparison, with 640,000 draws."""
    sample = data.Sampler(series, data.TRAIN_IDS, context, protocol=protocol)
    xx = np.zeros((context, context))
    xy = np.zeros((context, data.HORIZON))
    total = 0
    for x, y, scale in sample.batches(11, 0, 625, 1024):
        features, mean = design(x)
        features /= scale[:, None]
        xx += features.T @ features
        xy += features.T @ ((y - mean) / scale[:, None])
        total += len(x)
    d, v = np.linalg.eigh(xx / total)
    rhs = v.T @ (xy / total)
    cutoff = np.finfo(np.float64).eps * context * d[-1]
    validation = data.panel(series, "validation", context, protocol=protocol)
    features, mean = design(validation.history)
    errors, candidates = {}, []
    for alpha in data.RIDGE:
        inverse = np.divide(1., d + alpha, out=np.zeros_like(d), where=d + alpha > cutoff)
        coef = v @ (rhs * inverse[:, None])
        error = validation.scores(mean + features @ coef)["mse"]
        errors[str(alpha)] = error
        candidates.append((error, alpha, coef))
    _, alpha, coef = min(candidates, key=lambda item: item[0])
    return coef, {"selected_alpha": alpha, "validation_mse": errors, "examples": total}


def predict_ridge(x, coef):
    inputs, mean = design(x)
    return mean + inputs @ coef


def evaluate(series, root, *, protocol=data.SPLIT_VARIANCE):
    results, fits = {}, {}
    for context in data.CONTEXTS:
        weights, fit = fit_ridge(series, context, protocol=protocol)
        fits[str(context)] = fit
        print(f"Fitted ridge at {context} h with penalty {fit['selected_alpha']}", flush=True)
        methods = {"ridge": lambda x, _: predict_ridge(x, weights)}
        for period in (1, 24, 168):
            if context >= period:
                methods[f"repeat{period}"] = (
                    lambda x, _, lag=period: x[:, -lag + np.arange(data.HORIZON) % lag])
        for method, function in methods.items():
            values = data.evaluate(series, root, function, [context], protocol=protocol)
            results.setdefault(method, {}).update(values)
    summary = {"baselines": results, "fits": fits}
    if protocol != data.LEGACY:
        summary["protocol"] = protocol
    return summary
