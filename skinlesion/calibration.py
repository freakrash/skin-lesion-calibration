"""Temperature scaling (Guo et al. 2017, "On Calibration of Modern Neural Networks").

A single number T > 0 divides the logits before the softmax. T > 1 makes the
model less confident, T < 1 more confident. It never changes which class is
ranked first for a given image, so accuracy is exactly unchanged. One-vs-rest
AUC compares a class probability ACROSS images, so it can move slightly.
T is fitted on the VALIDATION set by minimising the negative log-likelihood.
"""
import numpy as np
from scipy.optimize import minimize_scalar

from .metrics import nll, softmax


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: nll(softmax(val_logits, float(np.exp(log_t))), val_labels),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    assert result.success, f"temperature fit failed: {result.message}"
    temperature = float(np.exp(result.x))
    assert 0.06 < temperature < 19.0, f"temperature {temperature} hit the search bound"
    return temperature
