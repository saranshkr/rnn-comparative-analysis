#!/usr/bin/env python3
import os, json, time, random
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch

def seed_everything(seed: int = 42):
    import numpy as _np, random as _random, torch as _torch
    _random.seed(seed)
    _np.random.seed(seed)
    _torch.manual_seed(seed)
    _torch.cuda.manual_seed_all(seed)
    _torch.backends.cudnn.deterministic = True
    _torch.backends.cudnn.benchmark = False

def get_activation(name: str):
    name = name.lower()
    if name == "relu":
        return torch.nn.ReLU()
    if name == "tanh":
        return torch.nn.Tanh()
    if name == "sigmoid":
        return torch.nn.Sigmoid()
    raise ValueError(f"Unsupported activation: {name}")

def load_vocab_size(vocab_pkl_path: str) -> int:
    import pickle
    with open(vocab_pkl_path, "rb") as f:
        obj = pickle.load(f)
    stoi = obj["stoi"]
    return int(max(stoi.values())) + 1

def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)

def timestamp() -> str:
    import time as _time
    return _time.strftime("%Y-%m-%d %H:%M:%S")

def make_run_id(cfg: Dict) -> str:
    parts = [
        cfg.get("model",""),
        cfg.get("activation",""),
        cfg.get("optimizer",""),
        f"seq{cfg.get('seq_len','')}",
        "clip" if cfg.get("grad_clip", False) else "noclip",
        f"dp{cfg.get('dropout',0.0)}",
        f"hs{cfg.get('hidden_size',0)}",
        f"nl{cfg.get('num_layers',0)}",
        f"ep{cfg.get('epochs',0)}",
        f"bs{cfg.get('batch_size',0)}",
        f"seed{cfg.get('seed',42)}"
    ]
    return "_".join(str(p) for p in parts if p != "")
