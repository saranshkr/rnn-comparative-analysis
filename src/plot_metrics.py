#!/usr/bin/env python3
"""
Create report-ready plots and a summary table from results/metrics.csv:

Outputs (to results/plots/):
- acc_vs_seq_length.png
- f1_vs_seq_length.png

Also writes:
- results/summary_table.csv
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

METRICS = Path("results/metrics.csv")
PLOTS  = Path("results/plots")
PLOTS.mkdir(parents=True, exist_ok=True)

def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    # Ensure required columns exist
    cols = ["model","activation","optimizer","seq_len","grad_clip","accuracy","f1_macro","train_time_epoch_sec"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"metrics.csv missing columns: {missing}")
    tbl = df.copy()
    # Normalize types
    tbl["seq_len"] = tbl["seq_len"].astype(int)
    tbl["grad_clip"] = tbl["grad_clip"].astype(int).map({0: "No", 1: "Yes"})
    tbl = tbl.rename(columns={
        "model": "Model",
        "activation": "Activation",
        "optimizer": "Optimizer",
        "seq_len": "Seq Length",
        "grad_clip": "Grad Clipping",
        "accuracy": "Accuracy",
        "f1_macro": "F1",
        "train_time_epoch_sec": "Epoch Time (s)"
    })
    # Sort by stage-like keys
    tbl = tbl[["Model","Activation","Optimizer","Seq Length","Grad Clipping","Accuracy","F1","Epoch Time (s)"]]
    return tbl

def plot_by_seq_len(df: pd.DataFrame, metric: str, out_path: Path, title: str, ylabel: str):
    # Aggregate mean and std for each sequence length
    g = df.groupby("seq_len").agg(
        mean_metric=(metric, "mean"),
        std_metric=(metric, "std"),
        n=("seq_len","count")
    ).reset_index().sort_values("seq_len")
    # Plot with error bars
    plt.figure()
    plt.errorbar(g["seq_len"], g["mean_metric"], yerr=g["std_metric"], fmt="-o")
    plt.title(title)
    plt.xlabel("Sequence Length")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def main():
    if not METRICS.exists():
        raise FileNotFoundError(f"{METRICS} not found")
    df = pd.read_csv(METRICS)
    # Save summary table
    table = summary_table(df)
    table_path = Path("results/summary_table.csv")
    table.to_csv(table_path, index=False)
    # Plots
    plot_by_seq_len(df, "accuracy", PLOTS / "acc_vs_seq_length.png",
                    "Accuracy vs Sequence Length (mean ± std)", "Accuracy")
    plot_by_seq_len(df, "f1_macro", PLOTS / "f1_vs_seq_length.png",
                    "F1 (macro) vs Sequence Length (mean ± std)", "F1 (macro)")
    print("[DONE] Wrote plots to results/plots/ and summary to results/summary_table.csv")

if __name__ == "__main__":
    main()
