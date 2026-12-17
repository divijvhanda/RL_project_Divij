"""Evaluate the non-learning baselines on the shared 1000 evaluation patients.

Baselines: no_medication, heuristic (Brady & Yeh 2026 rule), always_ad_treatment, random_valid.
These need no training. Each is evaluated under both episode rule sets.
Writes results/raw/baseline_<name>/final_eval_<rules>.{npz,json}.
Usage: python scripts/02_eval_baselines.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpaca_ablation.common import RAW, eval_starts, load_config, make_baseline, summarise_rollout  # noqa: E402
from alpaca_ablation.fast_env import ALPACACore, rollout_fixed_starts  # noqa: E402


def main():
    cfg = load_config(ROOT / "configs" / "full.json")
    core = ALPACACore(cohort_type=cfg["cohort_type"], time_delta_months=cfg["time_delta_months"])
    starts = eval_starts(core, cfg["final_eval_n_starts"], cfg["final_eval_seed"])
    vis = np.ones(core.n_obs, dtype=bool)
    fill = np.zeros(core.n_obs)
    for rules in ["original", "no_early_exit"]:
      for name in ["no_medication", "heuristic", "always_ad_treatment", "random_valid"]:
        res = rollout_fixed_starts(core, starts, make_baseline(name, core, seed=0), vis, fill, rules)
        out = RAW / f"baseline_{name}"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"final_eval_{rules}.npz", **{k: v for k, v in res.items() if k != "trajectory"},
                            trajectory=res["trajectory"].astype(np.float32))
        s = summarise_rollout(res, core.act_cols)
        s.update({"condition": f"baseline_{name}", "eval_rules": rules, "n_patients": int(len(starts)),
                  "mean_repairs": float(res["repairs"].mean()), "mean_clips": float(res["clips"].mean())})
        (out / f"final_eval_{rules}.json").write_text(json.dumps(s, indent=2))
        print(f"[{rules:13s}] {name:20s} return {s['mean_return']:7.2f} | per-step {s['mean_per_step_reward']:6.2f} | "
              f"final ADNI-Mem {s['mean_final_mem']:6.2f} | OOB {s['termination_fraction']['out_of_bounds']:.2f} | "
              f"len {s['mean_length']:.1f}")


if __name__ == "__main__":
    main()
