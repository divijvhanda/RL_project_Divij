"""Train one PPO agent for one observation condition and one seed, then evaluate it.

Usage:  python -m alpaca_ablation.train --config configs/full.json --seed 0 [--timesteps N] [--tag pilot]

Writes results/raw/<condition>_seed<seed>[_<tag>]/ containing:
  config.json        exact merged configuration used
  meta.json          software versions, hardware, wall-clock time, throughput
  train_episodes.csv every training episode (timestep, return, length, termination, final ADNI-Mem)
  learning_curve.csv deterministic evaluation on 200 fixed patients every 25k steps
  final_eval_<rules>.npz/.json  per-patient results on the 1000 fixed evaluation patients,
                     under BOTH rule sets ('original' and 'no_early_exit'), whatever the training rules
  model.zip, vecnormalize.pkl  trained policy and observation normaliser
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .common import RAW, environment_metadata, eval_starts, load_config, summarise_rollout
from .fast_env import ALPACACore, BatchedALPACAVecEnv, rollout_fixed_starts, visible_mask


def policy_fn_from_model(model, vecnorm):
    def fn(obs, full):
        o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
        a, _ = model.predict(o, deterministic=True)
        return a
    return fn


def main(argv=None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import VecNormalize

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=None, help="override total_timesteps (pilots only)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--outdir", default=str(RAW))
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.timesteps:
        cfg["total_timesteps"] = args.timesteps
    cfg["seed"] = args.seed
    run_id = f"{cfg['condition']}_seed{args.seed}" + (f"_{args.tag}" if args.tag else "")
    out = Path(args.outdir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    torch.set_num_threads(1)
    set_random_seed(args.seed)
    core = ALPACACore(cohort_type=cfg["cohort_type"], time_delta_months=cfg["time_delta_months"])
    rules = cfg["rules"]
    venv = BatchedALPACAVecEnv(core, n_envs=cfg["n_envs"], seed=args.seed, visible_groups=cfg["visible_groups"],
                               rules=rules)
    venv = VecNormalize(venv, norm_obs=cfg["normalize_obs"], norm_reward=cfg["normalize_reward"],
                        gamma=cfg["ppo"]["gamma"])
    raw_env = venv.venv
    vis = visible_mask(core.obs_cols, cfg["visible_groups"])
    fill = raw_env.fill

    p = dict(cfg["ppo"])
    net = p.pop("net_arch")
    model = PPO("MlpPolicy", venv, seed=args.seed, device="cpu", verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=net, vf=net)), **p)

    curve_starts = eval_starts(core, cfg["eval_curve_n_starts"], cfg["eval_curve_seed"])
    curve_rows = []

    class CurveCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_eval = 0

        def _evaluate(self):
            res = rollout_fixed_starts(core, curve_starts, policy_fn_from_model(self.model, venv), vis, fill, rules)
            s = summarise_rollout(res, core.act_cols)
            curve_rows.append({"timestep": self.num_timesteps, "mean_return": s["mean_return"],
                               "mean_final_mem": s["mean_final_mem"],
                               "frac_out_of_bounds": s["termination_fraction"]["out_of_bounds"],
                               "frac_constraint": s["termination_fraction"]["constraint"],
                               "mean_repairs": float(res["repairs"].mean()), "mean_clips": float(res["clips"].mean()),
                               "wall_s": time.time() - t_start})

        def _on_training_start(self):
            self._evaluate()
            self.next_eval = cfg["eval_curve_every"]

        def _on_step(self):
            if self.num_timesteps >= self.next_eval:
                self._evaluate()
                self.next_eval += cfg["eval_curve_every"]
            return True

    t_start = time.time()
    model.learn(total_timesteps=cfg["total_timesteps"], callback=CurveCallback(), progress_bar=False)
    train_s = time.time() - t_start

    # ---- final evaluation on the shared 1000 patients
    starts = eval_starts(core, cfg["final_eval_n_starts"], cfg["final_eval_seed"])
    t1 = time.time()
    summaries = {}
    for ev_rules in ("original", "no_early_exit"):
        res = rollout_fixed_starts(core, starts, policy_fn_from_model(model, venv), vis, fill, ev_rules)
        np.savez_compressed(out / f"final_eval_{ev_rules}.npz",
                            **{k: v for k, v in res.items() if k != "trajectory"},
                            trajectory=res["trajectory"].astype(np.float32))
        summ = summarise_rollout(res, core.act_cols)
        summ.update({"condition": cfg["condition"], "seed": args.seed, "train_rules": rules,
                     "eval_rules": ev_rules, "n_patients": int(len(starts)),
                     "mean_repairs": float(res["repairs"].mean()), "mean_clips": float(res["clips"].mean())})
        (out / f"final_eval_{ev_rules}.json").write_text(json.dumps(summ, indent=2))
        summaries[ev_rules] = summ
    eval_s = time.time() - t1

    # ---- logs
    with open(out / "learning_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)
    with open(out / "train_episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return", "length", "termination", "final_mem", "repairs", "clips"])
        for i, e in enumerate(raw_env.episode_log):
            w.writerow([i, round(e["return"], 5), e["length"], e["termination"], round(e["final_mem"], 5),
                        e["repairs"], e["clips"]])
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    meta = environment_metadata()
    meta.update({"run_id": run_id, "train_seconds": round(train_s, 1), "eval_seconds": round(eval_s, 1),
                 "env_steps": int(model.num_timesteps),
                 "steps_per_second": round(model.num_timesteps / train_s, 1)})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    so, sn = summaries["original"], summaries["no_early_exit"]
    print(f"[{run_id}] done in {train_s/60:.1f} min | return (original rules) {so['mean_return']:.2f}, "
          f"early exits {1 - so['termination_fraction']['horizon']:.2f} | return (no early exit) "
          f"{sn['mean_return']:.2f}, final ADNI-Mem {sn['mean_final_mem']:.2f}")


if __name__ == "__main__":
    main()
