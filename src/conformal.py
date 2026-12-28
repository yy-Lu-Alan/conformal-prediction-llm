"""Split conformal prediction, implemented from scratch with Numpy."""

import numpy as np

# default alpha is 0.1, corresponding to 90% prediction interval
def conformal_quantile(scores, alpha = 0.1):
    """Return the k-th smallest score where k = ceil((n+1)*(1-alpha))"""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n: #protection
        return np.inf
    return np.sort(scores)[k - 1]

def split_conformal_interval(model, X_cal, y_cal, X_test, alpha = 0.1):
    """Return lower and upper bounds for a model that is already fitted"""
    scores = np.abs(y_cal - model.predict(X_cal))
    q_hat = conformal_quantile(scores, alpha)
    y_pred = model.predict(X_test)
    lower = y_pred - q_hat
    upper = y_pred + q_hat
    return lower, upper