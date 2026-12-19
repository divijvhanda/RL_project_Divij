"""Test whether the early exits under the original rules are SELECTIVE.

Question: when the trained policy ends an episode early by emitting an invalid action,
is it quitting on patients who were going badly?

Design: the original-rules and no-early-exit evaluations use the SAME 1,000 start states
and the SAME deterministic policy, so patient i is the same person in both. Up to the first
repair or clip the two trajectories are identical. We can therefore group patients by how
their episode ended under the ORIGINAL rules, and then read off what happened to those same
patients when the corrected rules forced the policy to treat them for the full 11 years.

If the exits are selective, patients the policy quit on will have clearly worse
forced-continuation outcomes than patients it carried to the horizon.

Usage:  python scripts/06_early_exit_selectivity.py [--condition full_original] [--tag ""]
Writes: results/tables/early_exit_selectivity.csv   (one row per seed x termination group)
        results/tables/early_exit_selectivity.json  (summary + paired test across seeds)
        figures/fig7_early_exit_selectivity.pdf/.png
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
RAW, TAB, FIG = ROOT / "results" / "raw", ROOT / "results" / "tables", ROOT / "figures"
GROUPS = {0: "ran full 11 years", 1: "ended: state out of range", 2: "ended: invalid action"}


def find_runs(cond, tag):
    suf = f"_{tag}" if tag else ""
    out = []
    for d in sorted(RAW.glob(f"{cond}_seed*{suf}")):
        name = d.name[len(cond) + 5:]
        seed = name[:-len(suf)] if suf else name
        if d.is_dir() and seed.isdigit() \
           and (d / "final_eval_original.npz").exists() \
           and (d / "final_eval_no_early_exit.npz").exists():
            out.append((int(seed), d))
    return out


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="full_original")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    runs = find_runs(args.condition, args.tag)
    if not runs:
        sys.exit(f"No runs found for {args.condition}. Run scripts/run_all.py first.")

    rows, per_seed = [], []
    for seed, d in runs:
        o = np.load(d / "final_eval_original.npz")
        n = np.load(d / "final_eval_no_early_exit.npz")
        term = o["termination"]
        if len(term) != len(n["return"]):
            sys.exit(f"{d.name}: the two evaluations have different patient counts")
        first_reward = np.array([r[0] if np.isfinite(r[0]) else np.nan for r in o["rewards"]])
        entry = {"seed": seed}
        for code, label in GROUPS.items():
            m = term == code
            if m.sum() == 0:
                continue
            rows.append({
                "condition": args.condition, "seed": seed, "group": label,
                "n_patients": int(m.sum()),
                "fraction": round(float(m.mean()), 4),
                "orig_return": round(float(o["return"][m].mean()), 4),
                "orig_length": round(float(o["length"][m].mean()), 3),
                "first_step_reward": round(float(np.nanmean(first_reward[m])), 4),
                "forced_return": round(float(n["return"][m].mean()), 4),
                "forced_final_mem": round(float(n["final_mem"][m].mean()), 4),
            })
            entry[f"forced_return__{code}"] = float(n["return"][m].mean())
            entry[f"forced_mem__{code}"] = float(n["final_mem"][m].mean())
            entry[f"first_reward__{code}"] = float(np.nanmean(first_reward[m]))
        per_seed.append(entry)

    TAB.mkdir(parents=True, exist_ok=True)
    with open(TAB / "early_exit_selectivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- paired comparison across seeds: invalid-action quitters vs full-horizon patients
    summary = {"condition": args.condition, "n_seeds": len(per_seed)}
    have = [e for e in per_seed if "forced_return__2" in e and "forced_return__0" in e]
    if len(have) >= 2:
        q = np.array([e["forced_return__2"] for e in have])   # quit on
        c = np.array([e["forced_return__0"] for e in have])   # carried to horizon
        diff = q - c
        t, p = stats.ttest_rel(q, c)
        lo, hi = ci95(diff)
        summary["forced_return_quit_mean"] = float(q.mean())
        summary["forced_return_completed_mean"] = float(c.mean())
        summary["difference_mean"] = float(diff.mean())
        summary["difference_ci95"] = [lo, hi]
        summary["paired_t"] = float(t)
        summary["p_value"] = float(p)
        summary["selective"] = bool(hi < 0)
        qm = np.array([e["forced_mem__2"] for e in have])
        cm = np.array([e["forced_mem__0"] for e in have])
        summary["forced_final_mem_quit_mean"] = float(qm.mean())
        summary["forced_final_mem_completed_mean"] = float(cm.mean())
        summary["forced_final_mem_difference"] = float((qm - cm).mean())
    (TAB / "early_exit_selectivity.json").write_text(json.dumps(summary, indent=2))

    # ---- console
    print(f"\nEarly-exit selectivity, {args.condition} ({len(runs)} seeds), "
          f"patients grouped by how the ORIGINAL-rules episode ended:\n")
    print(f"{'group':30s} {'n':>5s} {'orig ret':>9s} {'1st rwd':>8s} {'forced ret':>11s} {'forced mem':>11s}")
    for code, label in GROUPS.items():
        g = [r for r in rows if r["group"] == label]
        if not g:
            continue
        print(f"{label:30s} {np.mean([r['n_patients'] for r in g]):5.0f} "
              f"{np.mean([r['orig_return'] for r in g]):9.2f} "
              f"{np.mean([r['first_step_reward'] for r in g]):8.2f} "
              f"{np.mean([r['forced_return'] for r in g]):11.2f} "
              f"{np.mean([r['forced_final_mem'] for r in g]):11.2f}")
    if "difference_mean" in summary:
        lo, hi = summary["difference_ci95"]
        print(f"\nForced-continuation return: patients quit on {summary['forced_return_quit_mean']:.2f} vs "
              f"carried to horizon {summary['forced_return_completed_mean']:.2f}")
        print(f"difference {summary['difference_mean']:.2f} [{lo:.2f}, {hi:.2f}], "
              f"paired t = {summary['paired_t']:.2f}, p = {summary['p_value']:.2e}")
        print("Selective censoring supported" if summary["selective"]
              else "No evidence of selective censoring")

    # ---- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                             "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "DejaVu Sans",
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.edgecolor": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                             "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
                             "savefig.dpi": 300, "savefig.bbox": "tight"})
        labels = [l for c, l in GROUPS.items() if any(r["group"] == l for r in rows)]
        fig, ax = plt.subplots(figsize=(3.5, 2.0))
        for i, lab in enumerate(labels):
            vals = [r["forced_return"] for r in rows if r["group"] == lab]
            jit = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(i + jit, vals, s=13, color="#257de0", alpha=0.45, lw=0, zorder=2)
            lo, hi = ci95(vals)
            m = float(np.mean(vals))
            ax.errorbar(i + 0.28, m, yerr=(m - lo if np.isfinite(lo) else 0), fmt="o", ms=5,
                        color="#257de0", capsize=2.5, zorder=3)
        ax.set_xticks(range(len(labels)), [l.replace("ended: ", "ended:\n").replace("ran full ", "ran full\n")
                                           for l in labels])
        ax.set_ylabel("Return when forced to\ntreat for 11 years")
        ax.set_xlabel("How the episode ended under the original rules")
        ax.grid(axis="x", visible=False)
        FIG.mkdir(exist_ok=True)
        fig.savefig(FIG / "fig7_early_exit_selectivity.pdf")
        fig.savefig(FIG / "fig7_early_exit_selectivity.png")
        plt.close(fig)
        print("\nwrote figures/fig7_early_exit_selectivity.pdf")
    except Exception as e:
        print(f"(figure skipped: {type(e).__name__}: {e})")
    print(f"tables written to {TAB.relative_to(ROOT)}/early_exit_selectivity.csv/.json")


if __name__ == "__main__":
    main()
