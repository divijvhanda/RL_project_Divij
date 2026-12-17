"""Re-evaluate a saved run (model.zip + vecnormalize.pkl) under both episode rule sets.

Usage: python scripts/03_reevaluate_model.py results/raw/<run_id>
Useful if evaluation code changes after training; rewrites final_eval_<rules>.{npz,json}.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpaca_ablation.common import eval_starts, summarise_rollout  # noqa: E402
from alpaca_ablation.fast_env import ALPACACore, BatchedALPACAVecEnv, rollout_fixed_starts, visible_mask  # noqa: E402
from alpaca_ablation.train import policy_fn_from_model  # noqa: E402


def main(run_dir):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    run = Path(run_dir)
    cfg = json.loads((run / "config.json").read_text())
    core = ALPACACore(cohort_type=cfg["cohort_type"], time_delta_months=cfg["time_delta_months"])
    dummy = BatchedALPACAVecEnv(core, 1, 0, cfg["visible_groups"])
    vecnorm = VecNormalize.load(str(run / "vecnormalize.pkl"), dummy)
    vecnorm.training = False
    model = PPO.load(run / "model.zip", device="cpu")
    vis = visible_mask(core.obs_cols, cfg["visible_groups"])
    starts = eval_starts(core, cfg["final_eval_n_starts"], cfg["final_eval_seed"])
    for rules in ("original", "no_early_exit"):
        res = rollout_fixed_starts(core, starts, policy_fn_from_model(model, vecnorm), vis, dummy.fill, rules)
        np.savez_compressed(run / f"final_eval_{rules}.npz", **{k: v for k, v in res.items() if k != "trajectory"},
                            trajectory=res["trajectory"].astype(np.float32))
        s = summarise_rollout(res, core.act_cols)
        s.update({"condition": cfg["condition"], "seed": cfg["seed"], "train_rules": cfg.get("rules", "original"),
                  "eval_rules": rules, "n_patients": int(len(starts)),
                  "mean_repairs": float(res["repairs"].mean()), "mean_clips": float(res["clips"].mean())})
        (run / f"final_eval_{rules}.json").write_text(json.dumps(s, indent=2))
        print(f"{run.name} [{rules}] return {s['mean_return']:.2f} final ADNI-Mem {s['mean_final_mem']:.2f} "
              f"len {s['mean_length']:.1f} repairs/patient {s['mean_repairs']:.1f} clips/patient {s['mean_clips']:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
