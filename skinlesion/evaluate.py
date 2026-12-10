"""Evaluate every trained run under a folder on the held-out TEST split.

    python -m skinlesion.evaluate --runs-root runs --out results

For each run:
  1. fit the temperature on the VALIDATION logits
  2. choose the referral threshold on the VALIDATION set (calibrated probabilities)
  3. report test metrics before and after temperature scaling, with bootstrap
     confidence intervals, per-class sensitivity, and the referral operating point
Then summarise across seeds for each class-weighting condition.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .calibration import fit_temperature
from .clinical import choose_threshold, operating_point, referral_probability
from .data import load_splits, to_model_input
from .metrics import all_metrics, bootstrap_ci, per_class_sensitivity, softmax
from .model import build_model
from .train import get_device, load_config, predict_logits


def evaluate_run(run: Path, splits: dict) -> dict:
    cfg = load_config(run / "config.toml")
    info = json.loads((run / "run_info.json").read_text())
    ecfg, ccfg = cfg["eval"], cfg["clinical"]
    device = get_device(cfg["train"]["device"])
    ckpt = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(cfg["data"]["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    mean, std = np.array(ckpt["mean"]), np.array(ckpt["std"])

    logits, labels = {}, {}
    for split in ("val", "test"):
        logits[split] = predict_logits(model, to_model_input(splits[split][0], mean, std), device, cfg["train"]["batch_size"])
        labels[split] = splits[split][1]

    temperature = fit_temperature(logits["val"], labels["val"])
    result = {"run": run.name, "class_weighting": info["class_weighting"], "seed": info["seed"],
              "checkpoint_epoch": ckpt["epoch"], "temperature": temperature, "test": {}}
    for name, t in (("uncalibrated", 1.0), ("temperature_scaled", temperature)):
        probs = softmax(logits["test"], t)
        result["test"][name] = {
            "metrics": all_metrics(probs, labels["test"], ecfg["ece_bins"]),
            "ci": bootstrap_ci(probs, labels["test"], ecfg["ece_bins"], ecfg["n_bootstrap"], ecfg["bootstrap_seed"], ecfg["ci_level"]),
        }
    cal_test = softmax(logits["test"], temperature)
    result["per_class_sensitivity"] = per_class_sensitivity(cal_test, labels["test"])

    ref = ccfg["referral_classes"]
    val_truth, test_truth = np.isin(labels["val"], ref), np.isin(labels["test"], ref)
    threshold = choose_threshold(referral_probability(softmax(logits["val"], temperature), ref), val_truth, ccfg)
    result["referral"] = operating_point(referral_probability(cal_test, ref), test_truth, threshold)
    result["_reliability"] = {"uncalibrated": softmax(logits["test"], 1.0), "temperature_scaled": cal_test, "labels": labels["test"]}
    return result


def reliability_figure(results: list, n_bins: int, path: Path):
    """Observed accuracy against stated confidence. A perfectly calibrated model lies on the diagonal."""
    conditions = sorted({r["class_weighting"] for r in results})
    fig, axes = plt.subplots(1, len(conditions), figsize=(5 * len(conditions), 4.6), squeeze=False)
    edges = np.linspace(0, 1, n_bins + 1)
    for ax, cond in zip(axes[0], conditions):
        runs = [r for r in results if r["class_weighting"] == cond]
        for key, color, label in (("uncalibrated", "#c0392b", "before temperature scaling"), ("temperature_scaled", "#1f6fb2", "after temperature scaling")):
            probs = np.concatenate([r["_reliability"][key] for r in runs])  # pooled over seeds
            labels = np.concatenate([r["_reliability"]["labels"] for r in runs])
            conf, correct = probs.max(axis=1), probs.argmax(axis=1) == labels
            xs, ys = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (conf > lo) & (conf <= hi)
                if sel.sum() >= 20:  # bins with fewer predictions are too noisy to draw
                    xs.append(conf[sel].mean()); ys.append(correct[sel].mean())
            ax.plot(xs, ys, "o-", color=color, label=label)
        ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="perfect calibration")
        ax.set(xlim=(0.2, 1), ylim=(0.2, 1), xlabel="stated confidence", ylabel="observed accuracy",
               title=f"class weighting: {cond.replace('_', ' ')}  ({len(runs)} seeds pooled)")
        ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    runs = sorted(p.parent for p in args.runs_root.glob("*/run_info.json"))
    assert runs, f"no finished runs under {args.runs_root}"
    configs = {(r / "config.toml").read_text() for r in runs}
    assert len(configs) == 1, "runs were trained with different configs; they cannot be summarised together"
    cfg = load_config(runs[0] / "config.toml")
    splits = load_splits(cfg["data"])

    results = [evaluate_run(r, splits) for r in runs]
    args.out.mkdir(parents=True, exist_ok=True)
    reliability_figure(results, cfg["eval"]["ece_bins"], args.out / "reliability.png")
    for r in results:
        del r["_reliability"]

    summary = {}
    for cond in sorted({r["class_weighting"] for r in results}):
        group = [r for r in results if r["class_weighting"] == cond]
        entry = {"n_seeds": len(group), "seeds": [r["seed"] for r in group],
                 "temperature": [r["temperature"] for r in group]}
        for stage in ("uncalibrated", "temperature_scaled"):
            entry[stage] = {}
            for metric in group[0]["test"][stage]["metrics"]:
                v = np.array([r["test"][stage]["metrics"][metric] for r in group])
                entry[stage][metric] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
        sens = np.array([r["per_class_sensitivity"] for r in group])
        entry["per_class_sensitivity_mean"] = sens.mean(axis=0).tolist()
        for key in ("sensitivity", "specificity", "referral_rate", "threshold"):
            v = np.array([r["referral"][key] for r in group])
            entry["referral_" + key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None}
        summary[cond] = entry

    (args.out / "results.json").write_text(json.dumps({"summary": summary, "runs": results}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
