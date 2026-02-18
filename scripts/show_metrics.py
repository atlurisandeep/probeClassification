import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/workspace/out")
    args = parser.parse_args()

    out_dir = Path(args.out)
    metrics_path = out_dir / "metrics.json"
    epoch_csv = out_dir / "epoch_metrics.csv"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}")
    if not epoch_csv.exists():
        raise FileNotFoundError(f"Missing {epoch_csv}")

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    rows = []
    with open(epoch_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print("=== Summary ===")
    print(f"label_names: {metrics.get('label_names')}")
    print(f"best_epoch: {metrics.get('best_epoch')}")
    print(f"best_val_macro_f1: {metrics.get('best_val_macro_f1'):.4f}")

    final_eval = metrics.get("final_eval", {})
    print(
        (
            f"final_eval: loss={final_eval.get('loss', 0.0):.4f} "
            f"subset_acc={final_eval.get('subset_accuracy', 0.0):.4f} "
            f"macro_f1={final_eval.get('macro_f1', 0.0):.4f} "
            f"micro_f1={final_eval.get('micro_f1', 0.0):.4f}"
        )
    )

    print("\n=== Last 3 Epoch Rows ===")
    for row in rows[-3:]:
        print(
            (
                f"epoch={row['epoch']} train_loss={float(row['train_loss']):.4f} "
                f"val_loss={float(row['val_loss']):.4f} "
                f"val_macro_f1={float(row['val_macro_f1']):.4f} "
                f"val_micro_f1={float(row['val_micro_f1']):.4f} "
                f"seconds={float(row['epoch_seconds']):.2f}"
            )
        )

    print("\n=== Plot Files ===")
    for name in ["loss_curves.png", "val_f1_curves.png", "train_step_loss_curve.png"]:
        p = out_dir / name
        print(f"{name}: {'OK' if p.exists() else 'MISSING'}")


if __name__ == "__main__":
    main()
