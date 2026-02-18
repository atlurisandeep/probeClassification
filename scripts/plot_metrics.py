import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_csv(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/workspace/out")
    args = parser.parse_args()

    out_dir = Path(args.out)
    epoch_csv = out_dir / "epoch_metrics.csv"
    step_csv = out_dir / "train_step_metrics.csv"

    if not epoch_csv.exists():
        raise FileNotFoundError(f"Missing {epoch_csv}")
    if not step_csv.exists():
        raise FileNotFoundError(f"Missing {step_csv}")

    epoch_rows = load_csv(epoch_csv)
    step_rows = load_csv(step_csv)

    epochs = [int(r["epoch"]) for r in epoch_rows]
    train_loss = [float(r["train_loss"]) for r in epoch_rows]
    val_loss = [float(r["val_loss"]) for r in epoch_rows]
    val_macro_f1 = [float(r["val_macro_f1"]) for r in epoch_rows]
    val_micro_f1 = [float(r["val_micro_f1"]) for r in epoch_rows]

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, marker="o", label="train_loss")
    plt.plot(epochs, val_loss, marker="o", label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_macro_f1, marker="o", label="val_macro_f1")
    plt.plot(epochs, val_micro_f1, marker="o", label="val_micro_f1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Validation F1")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "val_f1_curves.png", dpi=150)
    plt.close()

    steps = [int(r["global_step"]) for r in step_rows]
    step_loss = [float(r["step_loss"]) for r in step_rows]
    plt.figure(figsize=(8, 5))
    plt.plot(steps, step_loss, linewidth=1.0)
    plt.xlabel("Global Step")
    plt.ylabel("Step Loss")
    plt.title("Training Step Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "train_step_loss_curve.png", dpi=150)
    plt.close()

    print(f"wrote {out_dir / 'loss_curves.png'}")
    print(f"wrote {out_dir / 'val_f1_curves.png'}")
    print(f"wrote {out_dir / 'train_step_loss_curve.png'}")


if __name__ == "__main__":
    main()
