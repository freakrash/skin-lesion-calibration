"""Evaluation metrics. All functions take NumPy arrays:
    probs  float64 (N, C), rows sum to 1
    labels int64   (N,)

Discrimination (can the model rank cases correctly?)
    accuracy, balanced_accuracy, macro_auc (one-vs-rest, unweighted class mean)
Calibration (do the stated probabilities mean what they say?)
    nll    negative log-likelihood, lower is better
    brier  multi-class Brier score, lower is better
    ece    expected calibration error (Guo et al. 2017): among predictions made
           with confidence ~p, how far is the observed accuracy from p?
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits.astype(np.float64) / temperature
    z = z - z.max(axis=1, keepdims=True)  # numerically stable
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _check(probs, labels):
    assert probs.ndim == 2 and labels.shape == (probs.shape[0],), f"{probs.shape} vs {labels.shape}"
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6), "rows of probs must sum to 1"


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> float:
    _check(probs, labels)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > lo) & (confidence <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(total)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    _check(probs, labels)
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    _check(probs, labels)
    onehot = np.eye(probs.shape[1])[labels]
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def all_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int) -> dict:
    _check(probs, labels)
    pred = probs.argmax(axis=1)
    return {
        "accuracy": float((pred == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_auc": float(roc_auc_score(labels, probs, multi_class="ovr", average="macro")),
        "nll": nll(probs, labels),
        "brier": brier(probs, labels),
        "ece": ece(probs, labels, n_bins),
    }


def per_class_sensitivity(probs: np.ndarray, labels: np.ndarray) -> list:
    """Recall of each class: of the true cases of class c, the share predicted as c."""
    pred = probs.argmax(axis=1)
    return [float((pred[labels == c] == c).mean()) for c in range(probs.shape[1])]


def bootstrap_ci(probs: np.ndarray, labels: np.ndarray, n_bins: int, n_bootstrap: int, seed: int, level: float) -> dict:
    """Percentile bootstrap confidence intervals over test cases.

    This captures uncertainty from the finite test set only, not from training
    randomness (that is reported separately as the spread across seeds).
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    draws = {}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        for name, value in all_metrics(probs[idx], labels[idx], n_bins).items():
            draws.setdefault(name, []).append(value)
    alpha = (1.0 - level) / 2.0
    return {name: [float(np.quantile(v, alpha)), float(np.quantile(v, 1 - alpha))] for name, v in draws.items()}
