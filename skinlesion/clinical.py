"""From seven class probabilities to one clinical decision: refer or not.

The classifier outputs a probability for each of seven lesion types. A clinic
needs a yes/no: "should this lesion be referred?". That takes two choices that
are clinical, not statistical:

  1. which classes count as "needs referral"   (config: clinical.referral_classes)
  2. how sure the model must be before it says "refer"   (choose_threshold below)
"""
import numpy as np


def referral_probability(probs: np.ndarray, referral_classes: list) -> np.ndarray:
    """P(lesion belongs to any referral class) = sum of those class probabilities. (N,C) -> (N,)"""
    return probs[:, referral_classes].sum(axis=1)


def choose_threshold(val_p_referral: np.ndarray, val_needs_referral: np.ndarray, clinical_cfg: dict) -> float:
    """Pick the probability cut-off above which a lesion is referred.

    val_p_referral:     (N,) model probability that each VALIDATION lesion needs referral
    val_needs_referral: (N,) bool, the truth for the same lesions
    clinical_cfg:       the [clinical] table of config.toml. Put any number your
                        rule needs there (for example `min_sensitivity`) and read
                        it as clinical_cfg["min_sensitivity"] -- no defaults in code.
    Returns a float in (0, 1).

    The threshold is chosen on validation data only and then applied, unchanged,
    to the test set. Choosing it on the test set would make the reported
    sensitivity and specificity optimistic.

    TODO(you): write the rule. The line below is a placeholder (refer when the
    model thinks referral is more likely than not) so the pipeline runs.
    """
    return 0.5


def operating_point(p_referral: np.ndarray, needs_referral: np.ndarray, threshold: float) -> dict:
    """Sensitivity, specificity, PPV, NPV and referral rate at a fixed threshold."""
    assert p_referral.shape == needs_referral.shape and needs_referral.dtype == bool
    assert 0.0 < threshold < 1.0, f"threshold must be in (0,1), got {threshold}"
    referred = p_referral >= threshold
    tp = int((referred & needs_referral).sum())
    fp = int((referred & ~needs_referral).sum())
    fn = int((~referred & needs_referral).sum())
    tn = int((~referred & ~needs_referral).sum())
    assert tp + fn > 0 and tn + fp > 0, "need both positive and negative cases"
    return {
        "threshold": float(threshold),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp) if tp + fp > 0 else None,
        "npv": tn / (tn + fn) if tn + fn > 0 else None,
        "referral_rate": float(referred.mean()),
        "missed_referrals": fn,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
