"""Compute every number reported in the paper from the raw per-patient results.

Usage: python scripts/04_analyze.py [--tag smoke]

Reads  results/raw/<condition>_seed<s>/final_eval_<rules>.npz  and  results/raw/baseline_*/
Writes results/tables/
  per_run.csv                one row per (run, evaluation rules)
  summary_by_condition.csv   mean, SD and 95% CI across seeds
  hypotheses.csv             H1-H3 tests (pre-specified in README.md)
  mechanism.csv              policy-variability vs return, and the matched-baseline advantages
  fixed_regimen.csv          'open-loop' control: each full-observation policy's majority drug
                             regimen given to every patient at every visit
  numbers.json               every value quoted in the paper text
  table_main.tex             LaTeX table for the paper
Statistics: the unit of replication is the training seed (n=5 per condition). 95% CIs use the
t distribution; condition-vs-full comparisons use Welch's t-test with Holm correction; the
retained-improvement ratio uses a percentile bootstrap over seeds (10,000 resamples, seed 0).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, TAB = ROOT / "results" / "raw", ROOT / "results" / "tables"
CONDITIONS = ["full_original", "full", "no_csf", "no_mri", "cog_demo", "demo_only"]
ABLATIONS = ["no_csf", "no_mri", "cog_demo", "demo_only"]
BASELINES = ["no_medication", "heuristic", "always_ad_treatment", "random_valid"]
RULES = ["original", "no_early_exit"]
LABEL = {"full_original": "PPO, full obs. (original rules)", "full": "PPO, full obs.",
         "no_csf": "PPO, no CSF", "no_mri": "PPO, no MRI", "cog_demo": "PPO, cognition + demographics",
         "demo_only": "PPO, demographics only"}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def run_metrics(npz):
    d = np.load(npz)
    term = d["termination"]
    return {"return": float(d["return"].mean()), "final_mem": float(d["final_mem"].mean()),
            "length": float(d["length"].mean()), "frac_horizon": float((term == 0).mean()),
            "frac_oob": float((term == 1).mean()), "frac_constraint": float((term == 2).mean()),
            "repairs": float(d["repairs"].mean()) if "repairs" in d else 0.0,
            "clips": float(d["clips"].mean()) if "clips" in d else 0.0}


def find_runs(cond, tag):
    suffix = f"_{tag}" if tag else ""
    runs = []
    for d in sorted(RAW.glob(f"{cond}_seed*{suffix}")):
        if not d.is_dir():
            continue
        name = d.name[len(cond) + 5:]
        seed_str = name[:-len(suffix)] if suffix else name
        if seed_str.isdigit() and (d / "final_eval_no_early_exit.npz").exists():
            runs.append((int(seed_str), d))
    return runs


def regimen_from_actions(actions):
    """Majority vote per drug over all decisions; repaired to a valid action."""
    a = actions.reshape(-1, actions.shape[-1]).astype(float)
    a = a[(a >= 0).all(axis=1)]
    return (a.mean(axis=0) > 0.5).astype(np.int64), a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)

    # ---------- per-run metrics
    rows, per = [], {}
    for cond in CONDITIONS:
        for seed, d in find_runs(cond, args.tag):
            for rules in RULES:
                m = run_metrics(d / f"final_eval_{rules}.npz")
                rows.append({"condition": cond, "seed": seed, "eval_rules": rules, **m})
                per.setdefault((cond, rules), []).append(m)
    for b in BASELINES:
        for rules in RULES:
            f = RAW / f"baseline_{b}" / f"final_eval_{rules}.npz"
            if f.exists():
                m = run_metrics(f)
                rows.append({"condition": f"baseline_{b}", "seed": "", "eval_rules": rules, **m})
                per[(f"baseline_{b}", rules)] = [m]
    if not rows:
        sys.exit("No results found. Run scripts/run_all.py first.")
    with open(TAB / "per_run.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------- summary across seeds
    summ = []
    for (cond, rules), ms in per.items():
        r = {"condition": cond, "eval_rules": rules, "n_seeds": len(ms)}
        for k in ["return", "final_mem", "length", "frac_horizon", "frac_oob", "frac_constraint", "repairs", "clips"]:
            x = np.array([m[k] for m in ms])
            lo, hi = ci95(x)
            r[f"{k}_mean"], r[f"{k}_sd"] = x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)
            r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = lo, hi
        summ.append(r)
    with open(TAB / "summary_by_condition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    S = {(r["condition"], r["eval_rules"]): r for r in summ}

    def seeds(cond, rules, key="return"):
        return np.array([m[key] for m in per.get((cond, rules), [])])

    numbers = {"n_eval_patients": 1000}
    for k, r in S.items():
        numbers[f"{k[0]}|{k[1]}"] = {kk: (None if isinstance(v, float) and np.isnan(v) else v)
                                    for kk, v in r.items() if kk not in ("condition", "eval_rules")}

    # ---------- hypotheses
    hyp = []
    nomed = S.get(("baseline_no_medication", "no_early_exit"), {}).get("return_mean", np.nan)

    # H1: PPO trained/evaluated under original rules ends >= 25% of episodes early via invalid actions
    x = seeds("full_original", "original", "frac_constraint")
    if len(x):
        lo, hi = ci95(x)
        hyp.append({"hypothesis": "H1", "test": "early exits through invalid actions (original rules) >= 0.25",
                    "estimate": x.mean(), "ci_lo": lo, "ci_hi": hi, "p_value": "",
                    "supported": bool(lo >= 0.25) if not np.isnan(lo) else ""})
        g_o, g_n = seeds("full_original", "original"), seeds("full_original", "no_early_exit")
        infl = 1 - (g_n - nomed) / (g_o - nomed)
        lo, hi = ci95(infl)
        numbers["H1_return_inflation_fraction"] = {"mean": float(infl.mean()), "ci_lo": lo, "ci_hi": hi}

    # H2/H3: retained improvement over no-medication, relative to full observation (no-early-exit rules)
    full = seeds("full", "no_early_exit")
    rng = np.random.default_rng(0)
    pvals, tmp = [], []
    for cond in ABLATIONS:
        c = seeds(cond, "no_early_exit")
        if len(c) < 2 or len(full) < 2:
            continue
        ratio = (c.mean() - nomed) / (full.mean() - nomed)
        boots = [(rng.choice(c, len(c)).mean() - nomed) / (rng.choice(full, len(full)).mean() - nomed)
                 for _ in range(10000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        t, p = stats.ttest_ind(c, full, equal_var=False)
        thr = {"no_csf": 0.9, "no_mri": 0.9, "cog_demo": 0.8, "demo_only": 0.5}[cond]
        if cond == "demo_only":
            label, sup = "H3", bool(hi < thr)
            test = f"retained improvement < {thr}"
        else:
            label, sup = "H2", bool(lo >= thr)
            test = f"retained improvement >= {thr}"
        tmp.append({"hypothesis": label, "test": f"{cond}: {test}", "estimate": ratio, "ci_lo": lo, "ci_hi": hi,
                    "diff_vs_full": c.mean() - full.mean(), "welch_t": t, "p_value": p, "supported": sup})
        pvals.append(p)
    # Holm correction over the ablation comparisons
    if pvals:
        order = np.argsort(pvals)
        m = len(pvals)
        adj = np.empty(m)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * pvals[i]))
            adj[i] = running
        for r, a in zip(tmp, adj):
            r["p_holm"] = a
    hyp += tmp
    keys = sorted({k for r in hyp for k in r.keys()}, key=lambda k: ["hypothesis", "test", "estimate", "ci_lo", "ci_hi", "diff_vs_full", "welch_t", "p_value", "p_holm", "supported"].index(k))
    with open(TAB / "hypotheses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(hyp)
    numbers["hypotheses"] = hyp

    # ---------- mechanism: does policy variability explain the ablation result?
    # Variability proxy = sum over medication classes of p(1-p) on the evaluation episodes,
    # i.e. how much a policy varies its prescriptions. Read from the per-run JSON summaries.
    mech_rows = []
    for cond in ABLATIONS + ["full"]:
        for seed, d in find_runs(cond, args.tag):
            f = d / "final_eval_no_early_exit.json"
            if not f.exists():
                continue
            js = json.loads(f.read_text())
            p_ = np.array(list(js["action_rate"].values()), dtype=float)
            mech_rows.append({"condition": cond, "seed": seed,
                              "variability": float((p_ * (1 - p_)).sum()),
                              "return": float(js["mean_return"])})
    if len(mech_rows) > 2:
        xs = np.array([r["variability"] for r in mech_rows])
        ys = np.array([r["return"] for r in mech_rows])
        r_pear, p_pear = stats.pearsonr(xs, ys)
        with open(TAB / "mechanism.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mech_rows[0].keys()))
            w.writeheader()
            w.writerows(mech_rows)
        numbers["variability_vs_return"] = {"pearson_r": float(r_pear), "p_value": float(p_pear),
                                            "n_runs": len(mech_rows)}
        print(f"\nPolicy variability vs return: r = {r_pear:.3f}, p = {p_pear:.2e}, n = {len(mech_rows)} runs")

    # ---------- early exits: absolute return vs advantage over a MATCHED baseline
    adv = {}
    for rules in RULES:
        g = S.get(("full_original", rules))
        b = S.get(("baseline_no_medication", rules))
        if g and b:
            adv[rules] = {"policy_return": g["return_mean"], "no_medication": b["return_mean"],
                          "advantage": g["return_mean"] - b["return_mean"]}
    if len(adv) == 2:
        numbers["matched_advantage_full_original"] = adv
        print(f"full_original advantage over matched no-medication baseline: "
              f"{adv['original']['advantage']:.2f} (original rules) vs "
              f"{adv['no_early_exit']['advantage']:.2f} (no early exit)")

    # ---------- open-loop control: give every patient the full policy's majority regimen
    from alpaca_ablation.common import eval_starts, load_config
    from alpaca_ablation.fast_env import ALPACACore, rollout_fixed_starts
    cfg = load_config(ROOT / "configs" / "full.json")
    core = ALPACACore(cfg["cohort_type"], cfg["time_delta_months"])
    starts = eval_starts(core, cfg["final_eval_n_starts"], cfg["final_eval_seed"])
    reg_rows = []
    for cond in ["full", "cog_demo", "full_original"]:
        for seed, d in find_runs(cond, args.tag):
            acts = np.load(d / "final_eval_no_early_exit.npz")["actions"]
            reg, decisions = regimen_from_actions(acts)
            reg_r, _ = core.repair_actions(reg[None])
            deviation = float((decisions != reg_r[0]).any(axis=1).mean())
            hamming = float((decisions != reg_r[0]).sum(axis=1).mean())
            res = rollout_fixed_starts(core, starts, lambda o, f, v=reg_r[0]: np.tile(v, (len(o), 1)),
                                       np.ones(core.n_obs, bool), np.zeros(core.n_obs), "no_early_exit")
            policy_ret = float(np.load(d / "final_eval_no_early_exit.npz")["return"].mean())
            reg_rows.append({"condition": cond, "seed": seed,
                             "regimen": ";".join(c.replace("_active", "") for c, v in zip(core.act_cols, reg_r[0]) if v),
                             "n_drugs": int(reg_r[0].sum()),
                             "frac_decisions_deviating_from_regimen": deviation,
                             "mean_drugs_differing_from_regimen": hamming,
                             "policy_return": policy_ret, "fixed_regimen_return": float(res["return"].mean()),
                             "fixed_regimen_final_mem": float(res["final_mem"].mean())})
    if reg_rows:
        with open(TAB / "fixed_regimen.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
            w.writeheader()
            w.writerows(reg_rows)
        fr = [r for r in reg_rows if r["condition"] == "full"]
        if fr:
            gap = np.array([r["policy_return"] - r["fixed_regimen_return"] for r in fr])
            dev = np.array([r["frac_decisions_deviating_from_regimen"] for r in fr])
            ham = np.array([r["mean_drugs_differing_from_regimen"] for r in fr])
            numbers["fixed_regimen_full"] = {
                "policy_minus_fixed_return_mean": float(gap.mean()), "ci": ci95(gap),
                "deviation_mean": float(dev.mean()), "deviation_ci": ci95(dev),
                "drugs_differing_mean": float(ham.mean()), "drugs_differing_ci": ci95(ham),
                "fixed_return_mean": float(np.mean([r["fixed_regimen_return"] for r in fr]))}

    # ---------- run-time and environment
    metas = [json.loads((d / "meta.json").read_text()) for c in CONDITIONS for _, d in find_runs(c, args.tag)
             if (d / "meta.json").exists()]
    if metas:
        mins = np.array([m["train_seconds"] for m in metas]) / 60
        numbers["compute"] = {"n_runs": len(metas), "train_minutes_mean": float(mins.mean()),
                              "train_minutes_total": float(mins.sum()),
                              "steps_per_second_mean": float(np.mean([m["steps_per_second"] for m in metas])),
                              "platform": metas[0]["platform"], "machine": metas[0]["machine"],
                              "cpu_count": metas[0]["cpu_count"], "packages": metas[0]["packages"],
                              "python": metas[0]["python"]}
    eq = RAW / "equivalence_check.json"
    if eq.exists():
        numbers["equivalence_check"] = json.loads(eq.read_text())
    (TAB / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float))

    # ---------- LaTeX table (no-early-exit evaluation unless stated)
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Policy & Return (11 y) & Final ADNI-Mem & Early exits$^\dagger$ \\", r"\midrule"]

    def fmt(cond, rules="no_early_exit"):
        r = S.get((cond, rules))
        if r is None:
            return None
        if r["n_seeds"] > 1:
            ret = f"{r['return_mean']:.2f} $\\pm$ {(r['return_ci_hi'] - r['return_mean']):.2f}"
            mem = f"{r['final_mem_mean']:.2f} $\\pm$ {(r['final_mem_ci_hi'] - r['final_mem_mean']):.2f}"
        else:
            ret, mem = f"{r['return_mean']:.2f}", f"{r['final_mem_mean']:.2f}"
        o = S.get((cond, "original"))
        ex = f"{(1 - o['frac_horizon_mean']) * 100:.0f}\\%" if o else "--"
        return ret, mem, ex
    for b, lab in [("baseline_no_medication", "No medication"), ("baseline_heuristic", "Heuristic"),
                   ("baseline_random_valid", "Random valid")]:
        v = fmt(b)
        if v:
            lines.append(f"{lab} & {v[0]} & {v[1]} & {v[2]} \\\\")
    lines.append(r"\midrule")
    for c in CONDITIONS:
        v = fmt(c)
        if v:
            lines.append(f"{LABEL[c]} & {v[0]} & {v[1]} & {v[2]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_main.tex").write_text("\n".join(lines) + "\n")

    # ---------- console summary
    print(f"{'condition':28s} {'rules':14s} n  return (95% CI)            final ADNI-Mem   early exits")
    for r in summ:
        print(f"{r['condition']:28s} {r['eval_rules']:14s} {r['n_seeds']}  {r['return_mean']:7.2f} "
              f"[{r['return_ci_lo']:7.2f},{r['return_ci_hi']:7.2f}]  {r['final_mem_mean']:6.2f}  "
              f"{1 - r['frac_horizon_mean']:.2f}")
    print("\nHypotheses:")
    for h in hyp:
        print(f"  {h['hypothesis']} {h['test']}: estimate {h['estimate']:.3f} "
              f"[{h['ci_lo']:.3f}, {h['ci_hi']:.3f}] supported={h['supported']}")
    if reg_rows:
        print("\nFixed-regimen control (no-early-exit rules):")
        for r in reg_rows:
            print(f"  {r['condition']} seed{r['seed']}: policy {r['policy_return']:.2f} vs fixed regimen "
                  f"{r['fixed_regimen_return']:.2f} | {r['n_drugs']} drugs | deviates on "
                  f"{r['frac_decisions_deviating_from_regimen']:.0%} of decisions "
                  f"(mean {r['mean_drugs_differing_from_regimen']:.1f} of 17 drugs differ)")
    print(f"\nTables written to {TAB.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
