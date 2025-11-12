#!/usr/bin/env python3
"""
Training script for controlled experiments.
Logs metrics per run to results/metrics.csv and saves per-epoch loss to results/losses/<run_id>.csv
"""
import argparse, time, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from utils import seed_everything, load_vocab_size, make_run_id, ensure_dir, timestamp
from models import RNNClassifier, LSTMClassifier, BiLSTMClassifier

class NpzSentimentDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def get_model(model_name: str, vocab_size: int, embed_dim: int, hidden_size: int, num_layers: int,
              dropout: float, activation: str, rnn_nonlinearity: str):
    name = model_name.lower()
    if name == "rnn":
        return RNNClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation, rnn_nonlinearity)
    elif name == "lstm":
        return LSTMClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation)
    elif name == "bilstm":
        return BiLSTMClassifier(vocab_size, embed_dim, hidden_size, num_layers, dropout, activation)
    else:
        raise ValueError(f"Unknown model: {model_name}")

def get_optimizer(opt_name: str, params, lr: float = 1e-3):
    name = opt_name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {opt_name}")

def train_one_epoch(model, loader, criterion, optimizer, device, do_clip: bool, clip_norm: float = 1.0):
    model.train()
    losses = []
    start = time.time()
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        if do_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        optimizer.step()
        losses.append(loss.item())
    dur = time.time() - start
    return float(np.mean(losses)), dur

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, gts = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        out = model(xb)
        preds.extend((out > 0.5).long().cpu().numpy().tolist())
        gts.extend(yb.long().cpu().numpy().tolist())
    acc = accuracy_score(gts, preds)
    f1 = f1_score(gts, preds, average="macro")
    return acc, f1

def append_metrics_row(csv_path: Path, row_dict):
    header = ["model","activation","optimizer","seq_len","grad_clip","dropout","hidden_size","num_layers",
              "batch_size","epochs","train_time_epoch_sec","accuracy","f1_macro","seed","timestamp"]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow(row_dict)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/")
    parser.add_argument("--results_csv", type=str, default="results/metrics.csv")
    parser.add_argument("--vocab_pkl", type=str, default="data/imdb_vocab.pkl")
    parser.add_argument("--seq_len", type=int, choices=[25,50,100], required=True)
    parser.add_argument("--model", type=str, choices=["RNN","LSTM","BiLSTM"], required=True)
    parser.add_argument("--activation", type=str, choices=["sigmoid","relu","tanh"], required=True)
    parser.add_argument("--optimizer", type=str, choices=["adam","sgd","rmsprop"], required=True)
    parser.add_argument("--grad_clip", action="store_true")
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rnn_nonlinearity", type=str, choices=["tanh","relu"], default="tanh",
                        help="Only applies to vanilla RNN")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)

    data_path = Path(args.data_dir) / f"imdb_seq_len{args.seq_len}.npz"
    if not data_path.exists():
        raise FileNotFoundError(f"Preprocessed file not found: {data_path}")
    npz = np.load(data_path)
    X_train, y_train = npz["X_train"], npz["y_train"]
    X_test, y_test = npz["X_test"], npz["y_test"]

    train_ds = NpzSentimentDataset(X_train, y_train)
    test_ds  = NpzSentimentDataset(X_test, y_test)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    vocab_size = load_vocab_size(args.vocab_pkl)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(args.model, vocab_size, args.embed_dim, args.hidden_size, args.num_layers,
                      args.dropout, args.activation, args.rnn_nonlinearity).to(device)
    criterion = nn.BCELoss()
    optimizer = get_optimizer(args.optimizer, model.parameters(), lr=args.lr)

    # Training loop
    per_epoch_losses = []
    per_epoch_times = []
    for ep in range(1, args.epochs + 1):
        train_loss, train_time = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                 do_clip=args.grad_clip, clip_norm=1.0)
        per_epoch_losses.append(train_loss)
        per_epoch_times.append(train_time)
        acc, f1 = evaluate(model, test_loader, device)
        print(f"Epoch {ep}/{args.epochs} | loss={train_loss:.4f} | acc={acc:.4f} | f1={f1:.4f} | time/epoch={train_time:.2f}s")

    avg_epoch_time = float(np.mean(per_epoch_times)) if per_epoch_times else 0.0
    acc, f1 = evaluate(model, test_loader, device)

    # Save per-epoch losses for later plotting
    cfg = vars(args).copy()
    run_id = make_run_id(cfg)
    losses_dir = Path("results/losses")
    losses_dir.mkdir(parents=True, exist_ok=True)
    with (losses_dir / f"{run_id}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch","train_loss","epoch_time_sec"])
        for i,(l,t) in enumerate(zip(per_epoch_losses, per_epoch_times), start=1):
            w.writerow([i, l, t])

    # Append a row to metrics.csv
    metrics_row = {
        "model": args.model,
        "activation": args.activation,
        "optimizer": args.optimizer,
        "seq_len": args.seq_len,
        "grad_clip": int(args.grad_clip),
        "dropout": args.dropout,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "train_time_epoch_sec": avg_epoch_time,
        "accuracy": acc,
        "f1_macro": f1,
        "seed": args.seed,
        "timestamp": timestamp()
    }
    results_csv = Path(args.results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    append_metrics_row(results_csv, metrics_row)

    print(f"[DONE] Run logged to {results_csv}")
    print(f"[LOSS] Per-epoch losses saved to results/losses/{run_id}.csv")

if __name__ == "__main__":
    main()
