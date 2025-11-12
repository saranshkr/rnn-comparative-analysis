#!/usr/bin/env python3
"""
Run controlled experiments WITHOUT duplicate configs.
- Generates the same 5 stages (Architecture, Activation, Optimizer, SeqLen, GradClip)
- Deduplicates runs across stages using a canonical run key
- Optionally skips runs already present in results/metrics.csv or losses/<run_id>.csv

Usage:
    python src/run_experiments.py [--skip-existing]

"""
import argparse
import csv
import subprocess
from pathlib import Path

RESULTS_CSV = Path("results/metrics.csv")
LOSSES_DIR = Path("results/losses")

BASE = {
    "activation": "relu",
    "optimizer": "adam",
    "seq_len": 50,
    "grad_clip": False,
    "model": "LSTM",
    "dropout": 0.3,
    "hidden_size": 64,
    "num_layers": 2,
    "epochs": 8,
    "batch_size": 32,
}

def run_id(cfg: dict) -> str:
    return "_".join([
        cfg["model"],
        cfg["activation"],
        cfg["optimizer"],
        f"seq{cfg['seq_len']}",
        "clip" if cfg["grad_clip"] else "noclip",
        f"dp{cfg['dropout']}",
        f"hs{cfg['hidden_size']}",
        f"nl{cfg['num_layers']}",
        f"ep{cfg['epochs']}",
        f"bs{cfg['batch_size']}",
        "seed42",
    ])

def already_in_metrics(cfg: dict) -> bool:
    if not RESULTS_CSV.exists():
        return False
    with RESULTS_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                if (r["model"] == cfg["model"]
                    and r["activation"] == cfg["activation"]
                    and r["optimizer"] == cfg["optimizer"]
                    and int(r["seq_len"]) == int(cfg["seq_len"])
                    and int(r["grad_clip"]) == (1 if cfg["grad_clip"] else 0)
                    and float(r["dropout"]) == float(cfg["dropout"])
                    and int(r["hidden_size"]) == int(cfg["hidden_size"])
                    and int(r["num_layers"]) == int(cfg["num_layers"])
                    and int(r["epochs"]) == int(cfg["epochs"])
                    and int(r["batch_size"]) == int(cfg["batch_size"])):
                    return True
            except Exception:
                continue
    return False

def should_skip(cfg: dict, skip_existing: bool) -> bool:
    if not skip_existing:
        return False
    rid = run_id(cfg)
    if (LOSSES_DIR / f"{rid}.csv").exists():
        return True
    if already_in_metrics(cfg):
        return True
    return False

def cmd_for(cfg: dict):
    cmd = [
        "python", "src/train.py",
        "--data_dir", "data/",
        "--results_csv", "results/metrics.csv",
        "--vocab_pkl", "data/imdb_vocab.pkl",
        "--model", cfg["model"],
        "--activation", cfg["activation"],
        "--optimizer", cfg["optimizer"],
        "--seq_len", str(cfg["seq_len"]),
        "--dropout", str(cfg["dropout"]),
        "--hidden_size", str(cfg["hidden_size"]),
        "--num_layers", str(cfg["num_layers"]),
        "--epochs", str(cfg["epochs"]),
        "--batch_size", str(cfg["batch_size"]),
    ]
    if cfg["grad_clip"]:
        cmd.append("--grad_clip")
    return cmd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs already present in results/metrics.csv or losses/")
    args = parser.parse_args()

    runs = []
    seen = set()

    def add(cfg):
        key = (cfg["model"], cfg["activation"], cfg["optimizer"], cfg["seq_len"],
               cfg["grad_clip"], cfg["dropout"], cfg["hidden_size"], cfg["num_layers"],
               cfg["epochs"], cfg["batch_size"])
        if key not in seen:
            seen.add(key)
            runs.append(cfg.copy())

    # Stage A — Architecture
    for m in ["RNN", "LSTM", "BiLSTM"]:
        cfg = BASE.copy(); cfg["model"] = m
        add(cfg)

    # Stage B — Activation
    for a in ["sigmoid", "relu", "tanh"]:
        cfg = BASE.copy(); cfg["activation"] = a; cfg["model"] = "LSTM"
        add(cfg)

    # Stage C — Optimizer
    for o in ["adam", "sgd", "rmsprop"]:
        cfg = BASE.copy(); cfg["optimizer"] = o; cfg["model"] = "LSTM"; cfg["activation"] = "relu"
        add(cfg)

    # Stage D — Sequence Length
    for L in [25, 50, 100]:
        cfg = BASE.copy(); cfg["seq_len"] = L; cfg["model"] = "LSTM"; cfg["activation"] = "relu"; cfg["optimizer"] = "adam"
        add(cfg)

    # Stage E — Gradient Clipping
    for clip in [False, True]:
        cfg = BASE.copy(); cfg["grad_clip"] = clip; cfg["model"] = "LSTM"; cfg["activation"] = "relu"; cfg["optimizer"] = "adam"; cfg["seq_len"] = 50
        add(cfg)

    print(f"[INFO] Scheduled {len(runs)} unique runs.")

    for i, cfg in enumerate(runs, start=1):
        if should_skip(cfg, args.skip_existing):
            print(f"[SKIP] {i}/{len(runs)} {run_id(cfg)} (existing)")
            continue
        print(f"""
============================================================
[{i}/{len(runs)}] Running:
 Model={cfg['model']} | Act={cfg['activation']} | Opt={cfg['optimizer']} | Seq={cfg['seq_len']} | Clip={cfg['grad_clip']}
============================================================
""".strip(), flush=True)
        subprocess.run(cmd_for(cfg))

    print("[DONE] All unique controlled experiments executed.")

if __name__ == "__main__":
    main()
