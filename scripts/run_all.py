"""Run every training job in the study, several in parallel, skipping finished runs.

Usage:
  python scripts/run_all.py                 # all 6 configs x 5 seeds (30 runs)
  python scripts/run_all.py --workers 3     # fewer parallel jobs (cooler laptop)
  python scripts/run_all.py --smoke         # 2,000-step check of the whole pipeline (~2 min)
  python scripts/run_all.py --configs full_original full --seeds 0 1

Each job runs `python -m alpaca_ablation.train --config configs/<name>.json --seed <s>` with one
CPU thread. A run counts as finished when results/raw/<name>_seed<s>/final_eval_no_early_exit.json
exists, so you can stop (Ctrl+C) and restart at any time; only unfinished runs are redone.
Progress is appended to results/raw/run_log.csv.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["full_original", "full", "no_csf", "no_mri", "cog_demo", "demo_only"]


def run_one(name, seed, timesteps, tag):
    run_id = f"{name}_seed{seed}" + (f"_{tag}" if tag else "")
    done = ROOT / "results" / "raw" / run_id / "final_eval_no_early_exit.json"
    if done.exists():
        return run_id, "skipped (already done)", 0.0
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONWARNINGS="ignore")
    cmd = [sys.executable, "-m", "alpaca_ablation.train", "--config", str(ROOT / "configs" / f"{name}.json"),
           "--seed", str(seed)]
    if timesteps:
        cmd += ["--timesteps", str(timesteps)]
    if tag:
        cmd += ["--tag", tag]
    log = ROOT / "results" / "raw" / f"{run_id}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    return run_id, "ok" if rc == 0 else f"FAILED (exit {rc}, see {log.name})", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="2,000 steps, seed 0, tag 'smoke'")
    ap.add_argument("--timesteps", type=int, default=None, help="override budget (pilots only, needs --tag)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.timesteps and not args.tag:
        ap.error("--timesteps changes the budget, so also give --tag to keep pilot runs separate")
    timesteps, tag, seeds = (2000, "smoke", [0]) if args.smoke else (args.timesteps, args.tag, args.seeds)

    # Create the shared evaluation patients once, before parallel jobs start.
    sys.path.insert(0, str(ROOT / "src"))
    import warnings
    warnings.filterwarnings("ignore")
    from alpaca_ablation.common import eval_starts, load_config
    from alpaca_ablation.fast_env import ALPACACore
    cfg = load_config(ROOT / "configs" / "full.json")
    core = ALPACACore(cfg["cohort_type"], cfg["time_delta_months"])
    eval_starts(core, cfg["final_eval_n_starts"], cfg["final_eval_seed"])
    eval_starts(core, cfg["eval_curve_n_starts"], cfg["eval_curve_seed"])

    jobs = [(c, s) for s in seeds for c in args.configs]
    print(f"{len(jobs)} runs, {args.workers} at a time. Logs: results/raw/<run>.log")
    logf = ROOT / "results" / "raw" / "run_log.csv"
    new = not logf.exists()
    t_all = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(logf, "a", newline="") as lf:
        w = csv.writer(lf)
        if new:
            w.writerow(["finished_at", "run_id", "status", "minutes"])
        futs = [ex.submit(run_one, c, s, timesteps, tag) for c, s in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            run_id, status, secs = fut.result()
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), run_id, status, round(secs / 60, 1)])
            lf.flush()
            el = (time.time() - t_all) / 60
            print(f"[{i}/{len(jobs)}] {run_id}: {status} ({secs/60:.1f} min) | elapsed {el:.0f} min", flush=True)
    print("All done. Next: python scripts/04_analyze.py && python scripts/05_make_figures.py")


if __name__ == "__main__":
    main()
