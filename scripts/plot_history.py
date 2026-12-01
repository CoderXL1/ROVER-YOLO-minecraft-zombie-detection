"""Plot training history from grid_yolo.py as a PNG."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_history(source, output):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Empty training history")
    epochs = [int(row["epoch"]) for row in rows]
    train = [float(row["train_loss"]) for row in rows]
    val = [float(row["val_loss"]) for row in rows]
    ap = [float(row["val_map50"]) for row in rows]
    fig, (loss_ax, ap_ax) = plt.subplots(1, 2, figsize=(10,4), layout="constrained")
    loss_ax.plot(epochs, train, label="Train", color="#005f73")
    loss_ax.plot(epochs, val, label="Validation", color="#ba4c10")
    loss_ax.set(xlabel="Epoch", ylabel="Loss", title="Detection loss")
    loss_ax.legend()
    ap_ax.plot(epochs, ap, color="#005f73")
    ap_ax.set(xlabel="Epoch", ylabel="mAP50", title="Validation mAP50", ylim=(0,1.02))
    for ax in (loss_ax, ap_ax):
        ax.grid(axis="y", alpha=.24)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot_history(args.history, args.out)
