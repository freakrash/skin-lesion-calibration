"""Train one model.

    python -m skinlesion.train --config config.toml --class-weighting none --seed 0 --out runs/none_s0

--class-weighting and --seed are the experimental variables, so they are
required arguments. Everything else comes from the config file. The TEST split
is never touched here: model selection uses the validation split only.
"""
import argparse
import json
import platform
import shutil
import tomllib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import augment, channel_stats, load_splits, to_model_input
from .metrics import all_metrics, softmax
from .model import build_model


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_device(name: str) -> torch.device:
    if name == "mps":
        assert torch.backends.mps.is_available(), "config asks for mps but it is not available"
    elif name == "cuda":
        assert torch.cuda.is_available(), "config asks for cuda but it is not available"
    elif name != "cpu":
        raise ValueError(f"unknown device {name!r}")
    return torch.device(name)


@torch.no_grad()
def predict_logits(model, x: torch.Tensor, device, batch_size: int) -> np.ndarray:
    """Logits for every row of x, in order. (N,3,28,28) -> float64 (N,C)."""
    model.eval()
    out = [model(x[i : i + batch_size].to(device)).float().cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy().astype(np.float64)


def class_weights(labels: np.ndarray, n_classes: int, scheme: str) -> torch.Tensor | None:
    """Loss weight per class.

    none:              every case counts the same (the benchmark default).
    inverse_frequency: w_c = N / (C * n_c), so every CLASS counts the same in
                       total; a rare class is not drowned out by a common one.
    """
    if scheme == "none":
        return None
    if scheme == "inverse_frequency":
        counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        assert (counts > 0).all(), "a class has no training cases"
        return torch.tensor(len(labels) / (n_classes * counts), dtype=torch.float32)
    raise ValueError(f"unknown class weighting {scheme!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--class-weighting", choices=["none", "inverse_frequency"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg, n_classes = cfg["train"], cfg["data"]["n_classes"]
    device = get_device(tcfg["device"])
    torch.manual_seed(args.seed)
    shuffle_rng = torch.Generator().manual_seed(args.seed)

    args.out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    shutil.copy(args.config, args.out / "config.toml")

    splits = load_splits(cfg["data"])
    mean, std = channel_stats(splits["train"][0])
    x_train, y_train = to_model_input(splits["train"][0], mean, std), torch.from_numpy(splits["train"][1])
    x_val, y_val = to_model_input(splits["val"][0], mean, std), splits["val"][1]

    model = build_model(n_classes).to(device)
    weights = class_weights(splits["train"][1], n_classes, args.class_weighting)
    weights = weights.to(device) if weights is not None else None
    steps_per_epoch = int(np.ceil(len(x_train) / tcfg["batch_size"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tcfg["epochs"] * steps_per_epoch)

    select, best, history = tcfg["select_metric"], -float("inf"), []
    for epoch in range(tcfg["epochs"]):
        model.train()
        order = torch.randperm(len(x_train), generator=shuffle_rng)
        losses = []
        for i in range(0, len(order), tcfg["batch_size"]):
            idx = order[i : i + tcfg["batch_size"]]
            xb = augment(x_train[idx], shuffle_rng) if tcfg["augment"] else x_train[idx]
            loss = F.cross_entropy(model(xb.to(device)), y_train[idx].to(device), weight=weights)
            assert torch.isfinite(loss), f"loss became {loss.item()} at epoch {epoch}"
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())

        val_logits = predict_logits(model, x_val, device, tcfg["batch_size"])
        val = all_metrics(softmax(val_logits, 1.0), y_val, cfg["eval"]["ece_bins"])
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val})
        if val[select] > best:
            best = val[select]
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "mean": mean.tolist(), "std": std.tolist()}, args.out / "best.pt")
        print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val acc {val['accuracy']:.3f}  "
              f"bal-acc {val['balanced_accuracy']:.3f}  AUC {val['macro_auc']:.3f}  ECE {val['ece']:.3f}", flush=True)

    (args.out / "history.json").write_text(json.dumps(history, indent=2))
    (args.out / "run_info.json").write_text(json.dumps({
        "class_weighting": args.class_weighting, "seed": args.seed, "device": str(device),
        "best_val_" + select: best, "torch": torch.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
    }, indent=2))


if __name__ == "__main__":
    main()
