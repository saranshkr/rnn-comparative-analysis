#!/usr/bin/env python3
"""
evaluate.py — Generate all report artifacts from results/metrics.csv and results/losses/*.csv

It orchestrates:
  1) Sequence-length plots + summary table  -> src/plot_metrics.py
  2) Best/Worst loss curves                 -> src/plot_losses.py

Usage:
  python src/evaluate.py
"""
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics.csv"
PLOTS   = ROOT / "results" / "plots"

def run(cmd):
    print("[eval] $", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False)

def main():
    if not METRICS.exists():
        print(f"[eval][ERROR] Missing {METRICS}. Run training first.", file=sys.stderr)
        sys.exit(1)

    PLOTS.mkdir(parents=True, exist_ok=True)

    # 1) Metrics plots + summary table
    run([sys.executable, str(ROOT / "src" / "plot_metrics.py")])

    # 2) Loss curves (best & worst by F1)
    run([sys.executable, str(ROOT / "src" / "plot_losses.py")])

    print("[eval] Done. Artifacts written to:")
    print(f"  - {ROOT / 'results' / 'plots' / 'acc_vs_seq_length.png'}")
    print(f"  - {ROOT / 'results' / 'plots' / 'f1_vs_seq_length.png'}")
    print(f"  - {ROOT / 'results' / 'plots' / 'loss_curve_best.png'} (if loss CSV found)")
    print(f"  - {ROOT / 'results' / 'plots' / 'loss_curve_worst.png'} (if loss CSV found)")
    print(f"  - {ROOT / 'results' / 'summary_table.csv'}")

if __name__ == "__main__":
    main()
