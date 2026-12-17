"""Shared helpers: configs, fixed evaluation starts, baseline policies, metadata."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
RAW = RESULTS / "raw"


def load_config(path: str | Path) -> dict:
    """Merge configs/base.json with a condition config (condition keys win)."""
    path = Path(path)
    base = json.loads((ROOT / "configs" / "base.json").read_text())
    cond = json.loads(path.read_text())
    cfg = {**base, **cond}
    cfg["ppo"] = {**base.get("ppo", {}), **cond.get("ppo", {})}
    return cfg


def eval_starts(core, n: int, seed: int) -> np.ndarray:
    """Fixed evaluation start states, shared by every policy (paired evaluation).

    Cached to results/eval_starts_<cohort>_n<n>_seed<seed>.npy so all runs use identical patients.
    """
    f = RESULTS / f"eval_starts_{core.cohort_type}_n{n}_seed{seed}.npy"
    if f.exists():
        return np.load(f)
    rng = np.random.default_rng(seed)
    starts = np.stack([core.sample_start(rng) for _ in range(n)])
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.save(f, starts)
    return starts


# ---------------------------------------------------------------- baseline policies
def make_baseline(name: str, core, seed: int = 0):
    nomed, ad = core.no_med_idx, core.act_cols.index("AD Treatment_active")
    mem = core.mem_idx
    rng = np.random.default_rng(seed)

    def no_medication(obs, full):
        a = np.zeros((obs.shape[0], core.n_act), dtype=np.int64)
        a[:, nomed] = 1
        return a

    def heuristic(obs, full):
        # Brady & Yeh (2026): 'No Medication' unless ADNI-Mem < -0.1, then 'AD Treatment'
        a = np.zeros((obs.shape[0], core.n_act), dtype=np.int64)
        low = full[:, mem] < -0.1
        a[low, ad] = 1
        a[~low, nomed] = 1
        return a

    def always_ad(obs, full):
        a = np.zeros((obs.shape[0], core.n_act), dtype=np.int64)
        a[:, ad] = 1
        return a

    def random_valid(obs, full):
        # each medication class independently with p=0.5, never combined with 'No Medication'
        a = (rng.random((obs.shape[0], core.n_act)) < 0.5).astype(np.int64)
        a[:, nomed] = 0
        empty = a.sum(axis=1) == 0
        a[empty, nomed] = 1
        return a

    return {"no_medication": no_medication, "heuristic": heuristic,
            "always_ad_treatment": always_ad, "random_valid": random_valid}[name]


def environment_metadata() -> dict:
    import importlib.metadata as md
    pk = {}
    for p in ["ALPACA-DT-Sim", "torch", "stable-baselines3", "gymnasium", "numpy", "pandas", "scikit-learn"]:
        try:
            pk[p] = md.version(p)
        except Exception:
            pk[p] = "not installed"
    import os
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "machine": platform.machine(), "processor": platform.processor(),
        "cpu_count": os.cpu_count(), "packages": pk,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def summarise_rollout(res: dict, act_cols) -> dict:
    """Per-patient arrays -> summary dict (means) used in logs."""
    from .fast_env import TERM_NAMES
    term = res["termination"]
    lengths = np.maximum(res["length"], 1)
    act_rate = (res["action_counts"] / lengths[:, None]).mean(axis=0)
    return {
        "mean_return": float(res["return"].mean()),
        "mean_per_step_reward": float((res["return"] / lengths).mean()),
        "mean_final_mem": float(res["final_mem"].mean()),
        "mean_length": float(res["length"].mean()),
        "termination_fraction": {v: float((term == k).mean()) for k, v in TERM_NAMES.items()},
        "action_rate": dict(zip(act_cols, act_rate.round(4).tolist())),
    }
