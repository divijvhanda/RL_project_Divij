"""Generate every figure in the paper from the saved raw results.

Usage: python scripts/05_make_figures.py [--tag smoke]
Writes figures/fig*.pdf (vector, for the paper) and figures/fig*.png (preview).
Run scripts/04_analyze.py first (fixed-regimen values are read from results/tables/).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, TAB, FIG = ROOT / "results" / "raw", ROOT / "results" / "tables", ROOT / "figures"

# Validated categorical palette (light mode), fixed order; grey reserved for non-learning baselines.
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
GREY, DARK, MID = "#8a8a8a", "#191919", "#666666"
SEQ = "Blues"
COL_W, DBL_W = 3.5, 7.16  # IEEE column / page width (inches)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MID, "axes.labelcolor": DARK, "xtick.color": MID, "ytick.color": MID,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "pdf.fonttype": 42, "savefig.dpi": 300, "savefig.bbox": "tight",
})
NICE = {"full_original": "Full obs.\n(original rules)", "full": "Full\nobs.", "no_csf": "No\nCSF",
        "no_mri": "No\nMRI", "cog_demo": "Cognition\n+ demo.", "demo_only": "Demo.\nonly"}
LONG = {"full_original": "Full obs. (original rules)", "full": "Full observation", "no_csf": "No CSF",
        "no_mri": "No MRI", "cog_demo": "Cognition + demographics", "demo_only": "Demographics only"}
ABL = ["full", "no_csf", "no_mri", "cog_demo", "demo_only"]


def runs(cond, tag):
    suf = f"_{tag}" if tag else ""
    out = []
    for d in sorted(RAW.glob(f"{cond}_seed*{suf}")):
        s = d.name[len(cond) + 5:]
        s = s[:-len(suf)] if suf else s
        if d.is_dir() and s.isdigit() and (d / "final_eval_no_early_exit.npz").exists():
            out.append(d)
    return out


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def base(name, rules, key="return"):
    f = RAW / f"baseline_{name}" / f"final_eval_{rules}.npz"
    return float(np.load(f)[key].mean()) if f.exists() else np.nan


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", f"figures/{name}.pdf")


# ---------------------------------------------------------------- Fig 1: reproduction
def fig_reproduction(tag):
    paper = {"No medication": -17.81, "Heuristic": -15.10, "PPO": 3.38}
    ppo = [float(np.load(d / "final_eval_original.npz")["return"].mean()) for d in runs("full_original", tag)]
    ours = {"No medication": ([base("no_medication", "original")], 0),
            "Heuristic": ([base("heuristic", "original")], 0),
            "PPO": (ppo, ci(ppo))}
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    for i, k in enumerate(paper):
        vals, err = ours[k]
        ax.scatter(paper[k], i + 0.15, marker="D", s=26, facecolor="white", edgecolor=DARK, lw=1, zorder=3,
                   label="Brady & Yeh (2026)" if i == 0 else None)
        if len(vals) > 1:
            ax.scatter(vals, np.full(len(vals), i - 0.15), s=10, color=C[0], alpha=0.45, lw=0, zorder=2)
        ax.errorbar(np.mean(vals), i - 0.15, xerr=err, fmt="o", ms=5, color=C[0], ecolor=C[0], capsize=2,
                    zorder=4, label="This study (mean ± 95% CI)" if i == 0 else None)
    ax.set_yticks(range(len(paper)), list(paper))
    ax.invert_yaxis()
    ax.set_xlabel("Mean cumulative reward, 1,000 patients (original rules)")
    ax.axvline(0, color=MID, lw=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, handletextpad=0.3)
    ax.grid(axis="y", visible=False)
    save(fig, "fig1_reproduction")


# ---------------------------------------------------------------- Fig 2: how episodes end
def fig_early_exit(tag):
    rows = []
    for name, lab in [("no_medication", "No medication"), ("heuristic", "Heuristic"), ("random_valid", "Random valid")]:
        f = RAW / f"baseline_{name}" / "final_eval_original.npz"
        if f.exists():
            t = np.load(f)["termination"]
            rows.append((lab, [(t == k).mean() for k in (0, 1, 2)]))
    rr = runs("full_original", tag)
    if rr:
        fr = np.array([[(np.load(d / "final_eval_original.npz")["termination"] == k).mean() for k in (0, 1, 2)]
                       for d in rr])
        rows.append((f"PPO (n={len(rr)} seeds)", fr.mean(axis=0)))
    fig, ax = plt.subplots(figsize=(COL_W, 1.55))
    labels = ["Full 11 years", "State out of range (reward 0)", "Invalid action (reward −10)"]
    for i, (lab, v) in enumerate(rows):
        left = 0
        for k in range(3):
            ax.barh(i, v[k], left=left, height=0.62, color=C[k], edgecolor="white", linewidth=1.2,
                    label=labels[k] if i == 0 else None)
            if v[k] >= 0.08:
                ax.text(left + v[k] / 2, i, f"{v[k]*100:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="white" if k == 0 else DARK)
            left += v[k]
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of the 1,000 evaluation episodes, by how they end (original rules)")
    ax.grid(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.42), ncol=3, frameon=False, fontsize=6.2,
              handlelength=1, columnspacing=0.8)
    save(fig, "fig2_early_exits")


# ---------------------------------------------------------------- Fig 3: learning curves
def _curve(ax, rr, field, color, label=None):
    curves = [np.atleast_1d(np.genfromtxt(d / "learning_curve.csv", delimiter=",", names=True)) for d in rr]
    n = min(len(c) for c in curves)
    x = curves[0]["timestep"][:n] / 1e3
    Y = np.array([c[field][:n] for c in curves])
    m, h = Y.mean(0), np.array([ci(Y[:, k]) for k in range(n)])
    ax.plot(x, m, color=color)
    ax.fill_between(x, m - h, m + h, color=color, alpha=0.15, lw=0)
    if label:
        ax.text(x[-1], m[-1], " " + label, color=color, va="center", fontsize=6)
    return x


def fig_learning(tag):
    fig, axes = plt.subplots(1, 3, figsize=(DBL_W, 2.25))
    rr = runs("full_original", tag)
    if rr:
        _curve(axes[0], rr, "mean_return", C[0])
        axes[0].set_ylabel("Mean return")
        axes[0].set_title("(a) Return, original rules", loc="left")
        _curve(axes[1], rr, "frac_constraint", C[0])
        axes[1].set_ylim(0, 1)
        axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axes[1].set_ylabel("Ended by invalid action")
        axes[1].set_title("(b) Early exits, original rules", loc="left")
        for name, ls in [("no_medication", ":"), ("heuristic", "--")]:
            axes[0].axhline(base(name, "original"), color=GREY, ls=ls, lw=1)
            f = RAW / f"baseline_{name}" / "final_eval_original.npz"
            if f.exists():
                axes[1].axhline(float((np.load(f)["termination"] == 2).mean()), color=GREY, ls=ls, lw=1)
    ax = axes[2]
    for j, cond in enumerate(ABL):
        rr = runs(cond, tag)
        if rr:
            _curve(ax, rr, "mean_return", C[j])
            ax.plot([], [], color=C[j], label=LONG[cond])
    for name, ls, lab in [("no_medication", ":", "no medication"), ("heuristic", "--", "heuristic")]:
        y = base(name, "no_early_exit")
        ax.axhline(y, color=GREY, ls=ls, lw=1)
        ax.text(ax.get_xlim()[1], y, lab, color=MID, fontsize=6, va="bottom", ha="right")
    ax.set_ylabel("Mean 11-year return")
    ax.set_title("(c) Observation conditions, no early exit", loc="left")
    ax.legend(loc="upper left", frameon=False, fontsize=6, handlelength=1.2)
    for a in axes:
        a.set_xlabel("Training steps (thousands)")
    fig.subplots_adjust(wspace=0.38)
    save(fig, "fig3_learning_curves")


# ---------------------------------------------------------------- Fig 4: ablation result
def fig_ablation(tag):
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    for i, cond in enumerate(ABL):
        vals = [float(np.load(d / "final_eval_no_early_exit.npz")["return"].mean()) for d in runs(cond, tag)]
        if not vals:
            continue
        jit = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(i + jit, vals, s=12, color=C[0], alpha=0.5, lw=0, zorder=2)
        ax.errorbar(i + 0.28, np.mean(vals), yerr=ci(vals), fmt="o", ms=5, color=C[0], capsize=2.5, zorder=3)
    refs = [("no medication", base("no_medication", "no_early_exit"), ":"),
            ("heuristic", base("heuristic", "no_early_exit"), "--")]
    fr = TAB / "fixed_regimen.csv"
    if fr.exists():
        vals = [float(r["fixed_regimen_return"]) for r in csv.DictReader(open(fr)) if r["condition"] == "full"]
        if vals:
            refs.append(("full policy's fixed regimen", float(np.mean(vals)), "-."))
    for lab, y, ls in refs:
        ax.axhline(y, color=GREY, ls=ls, lw=1, zorder=1)
        ax.text(len(ABL) - 0.5, y, lab, color=MID, fontsize=6, va="bottom", ha="right")
    ax.set_xticks(range(len(ABL)), [NICE[c] for c in ABL])
    ax.set_xlim(-0.5, len(ABL) - 0.4)
    ax.set_ylabel("Mean 11-year return, 1,000 patients")
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_ablation")


# ---------------------------------------------------------------- Fig 5: memory trajectories
def fig_trajectories(tag):
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    years = np.arange(23) * 0.5
    mem_idx = 0  # ADNI_MEM is the first observation column
    for name, ls, lab in [("no_medication", ":", "No medication"), ("heuristic", "--", "Heuristic")]:
        f = RAW / f"baseline_{name}" / "final_eval_no_early_exit.npz"
        if f.exists():
            y = np.nanmean(np.load(f)["trajectory"][:, :, mem_idx], axis=0)
            ax.plot(years, y, color=GREY, ls=ls, lw=1.2)
            ax.text(years[-1], y[-1], " " + lab, color=MID, fontsize=6, va="center")
    for j, cond in enumerate(["full", "cog_demo", "demo_only"]):
        rr = runs(cond, tag)
        if not rr:
            continue
        Y = np.array([np.nanmean(np.load(d / "final_eval_no_early_exit.npz")["trajectory"][:, :, mem_idx], axis=0)
                      for d in rr])
        col = C[ABL.index(cond)]
        ax.plot(years, Y.mean(0), color=col)
        ax.fill_between(years, Y.mean(0) - [ci(Y[:, k]) for k in range(23)],
                        Y.mean(0) + [ci(Y[:, k]) for k in range(23)], color=col, alpha=0.15, lw=0)
        ax.plot([], [], color=col, label="PPO: " + LONG[cond].lower())
    ax.set_xlabel("Years from start of treatment")
    ax.set_ylabel("Mean ADNI-Mem (z-score)")
    ax.set_xlim(0, 11)
    ax.legend(loc="lower left", frameon=False, fontsize=6, handlelength=1.2)
    save(fig, "fig5_memory_trajectories")


# ---------------------------------------------------------------- Fig 6: drug choices
def fig_drugs(tag):
    import ALPACA_DT_Sim
    schema = json.loads((Path(ALPACA_DT_Sim.__file__).parent / "columns_schema.json").read_text())
    ACT_COLS = schema["action_cols"]
    conds = ["full_original"] + ABL
    M, labs = [], []
    for cond in conds:
        rr = runs(cond, tag)
        if not rr:
            continue
        rates = []
        for d in rr:
            a = np.load(d / "final_eval_no_early_exit.npz")["actions"].astype(float)
            a[a < 0] = np.nan
            rates.append(np.nanmean(a.reshape(-1, a.shape[-1]), axis=0))
        M.append(np.mean(rates, axis=0))
        labs.append(LONG[cond])
    if not M:
        return
    M = np.array(M)
    fig, ax = plt.subplots(figsize=(DBL_W, 1.9))
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(labs)), labs)
    ax.set_xticks(range(len(ACT_COLS)), [c.replace("_active", "") for c in ACT_COLS], rotation=40, ha="right")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]*100:.0f}", ha="center", va="center", fontsize=5.5,
                    color="white" if M[i, j] > 0.55 else DARK)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("% of visits prescribed", fontsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig6_drug_choices")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    tag = ap.parse_args().tag
    for f in (fig_reproduction, fig_early_exit, fig_learning, fig_ablation, fig_trajectories, fig_drugs):
        try:
            f(tag)
        except Exception as e:  # keep going so one missing input does not block the other figures
            print(f"SKIPPED {f.__name__}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
