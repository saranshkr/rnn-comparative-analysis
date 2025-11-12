#!/usr/bin/env python3
"""
Plot training loss vs. epochs for the best and worst models (by F1) from results/metrics.csv.

Outputs:
- results/plots/loss_curve_best.png
- results/plots/loss_curve_worst.png
- results/plots/loss_curve_notes.txt (what was plotted)
"""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# --- Config paths ---
METRICS_CSV = Path("results/metrics.csv")
LOSSES_DIR = Path("results/losses")
PLOTS_DIR = Path("results/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# --- Helpers ---
def row_to_run_id(row: pd.Series) -> str:
    """Reconstruct the run_id consistent with utils.make_run_id."""
    parts = [
        row.get("model",""),
        row.get("activation",""),
        row.get("optimizer",""),
        f"seq{int(row.get('seq_len',0))}",
        "clip" if int(row.get("grad_clip", 0)) else "noclip",
        f"dp{float(row.get('dropout',0.0))}",
        f"hs{int(row.get('hidden_size',0))}",
        f"nl{int(row.get('num_layers',0))}",
        f"ep{int(row.get('epochs',0))}",
        f"bs{int(row.get('batch_size',0))}",
        f"seed{int(row.get('seed',42))}",
    ]
    return "_".join(str(p) for p in parts if p != "")

def plot_loss(csv_path: Path, title: str, out_path: Path):
    df = pd.read_csv(csv_path)
    if not {"epoch","train_loss"}.issubset(set(df.columns)):
        raise ValueError(f"{csv_path} missing required columns epoch, train_loss")
    plt.figure()
    plt.plot(df["epoch"], df["train_loss"], marker="o")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def main():
    if not METRICS_CSV.exists():
        print(f"[ERROR] {METRICS_CSV} not found.")
        sys.exit(1)

    metrics = pd.read_csv(METRICS_CSV)
    if "f1_macro" not in metrics.columns:
        print("[ERROR] f1_macro column not found in metrics.csv")
        sys.exit(1)

    # Identify best and worst by F1
    best_idx = metrics["f1_macro"].idxmax()
    worst_idx = metrics["f1_macro"].idxmin()
    best_row = metrics.loc[best_idx]
    worst_row = metrics.loc[worst_idx]

    best_run_id = row_to_run_id(best_row)
    worst_run_id = row_to_run_id(worst_row)

    best_loss_csv = LOSSES_DIR / f"{best_run_id}.csv"
    worst_loss_csv = LOSSES_DIR / f"{worst_run_id}.csv"

    notes_path = PLOTS_DIR / "loss_curve_notes.txt"

    with open(notes_path, "w") as notes:
        notes.write("Loss Curves Generated:\n")
        notes.write(f"BEST by F1: run_id={best_run_id}\n{best_row.to_string()}\n\n")
        notes.write(f"WORST by F1: run_id={worst_run_id}\n{worst_row.to_string()}\n\n")

        if best_loss_csv.exists():
            plot_loss(best_loss_csv, f"Best Model (by F1): {best_row['model']} | Seq={int(best_row['seq_len'])}", PLOTS_DIR / "loss_curve_best.png")
            notes.write(f"[OK] Saved: {PLOTS_DIR / 'loss_curve_best.png'}\n")
        else:
            notes.write(f"[WARN] Missing loss CSV for BEST: {best_loss_csv}\n")

        if worst_loss_csv.exists():
            plot_loss(worst_loss_csv, f"Worst Model (by F1): {worst_row['model']} | Seq={int(worst_row['seq_len'])}", PLOTS_DIR / "loss_curve_worst.png")
            notes.write(f"[OK] Saved: {PLOTS_DIR / 'loss_curve_worst.png'}\n")
        else:
            notes.write(f"[WARN] Missing loss CSV for WORST: {worst_loss_csv}\n")

    print("[DONE] Check results/plots/ for images and notes.")

if __name__ == "__main__":
    main()
