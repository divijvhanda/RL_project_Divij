"""Check that the batched simulator reproduces the original ALPACAEnv transitions.

1. Runs N patients through the ORIGINAL single-patient ALPACAEnv with random valid
   medication choices, some 'No Medication' episodes and a few deliberate constraint
   violations, recording every action, state and reward.
2. Replays the same start states and actions through our batched simulator, all
   patients in one batch.
3. Reports the largest state and reward differences and whether every episode ends
   for the same reason. Writes results/raw/equivalence_check.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alpaca_ablation.fast_env import ALPACACore, TRUNC, OOB, CONSTRAINT, TERM_NAMES  # noqa: E402


def random_action(core, rng, p):
    a = np.zeros(core.n_act, dtype=np.int64)
    if p % 5 == 0:
        a[core.no_med_idx] = 1
        return a
    a = (rng.random(core.n_act) < 0.2).astype(np.int64)
    a[core.no_med_idx] = 0
    if a.sum() == 0:
        a[0] = 1
    return a


def run_original(core, n, seed):
    env, rng = core.ref, np.random.default_rng(seed)
    out, n_steps, t0 = [], 0, time.time()
    for p in range(n):
        s, _ = env.reset(seed=seed + p)
        rec = {"start": s.astype(np.float64), "actions": [], "states": [s.astype(np.float64)],
               "rewards": [], "term": TRUNC}
        while True:
            a = random_action(core, rng, p)
            if p % 13 == 7 and len(rec["actions"]) == 3:
                a = np.zeros(core.n_act, dtype=np.int64)  # deliberate 'no action' violation
            rec["actions"].append(a)
            s2, r, te, tr, info = env.step(a)
            n_steps += 1
            rec["rewards"].append(float(r))
            if te and "constraint_violation" in info:
                rec["term"] = CONSTRAINT
                break
            if te and info.get("termination_reason") == "state_out_of_bounds":
                rec["term"] = OOB
                break
            rec["states"].append(np.asarray(s2, dtype=np.float64))
            if tr:
                break
        out.append(rec)
    return out, n_steps, time.time() - t0


def run_batched(core, recs):
    B = len(recs)
    state = np.stack([r["start"] for r in recs])
    seq = np.zeros((B, core.max_len, core.n_in), dtype=np.float32)
    seq_len = np.zeros(B, dtype=int)
    alive = np.ones(B, dtype=bool)
    traj = np.full((B, core.max_len + 1, core.n_obs), np.nan)
    traj[:, 0] = state
    rewards = np.full((B, core.max_len), np.nan)
    term = np.full(B, TRUNC)
    t0 = time.time()
    for t in range(core.max_len):
        idx = np.where(alive)[0]
        if not len(idx):
            break
        a = np.stack([recs[i]["actions"][t] for i in idx])
        viol = core.constraint_violation(a)
        vi = idx[viol]
        rewards[vi, t] = -10.0
        term[vi] = CONSTRAINT
        alive[vi] = False
        go, ag = idx[~viol], a[~viol]
        if len(go):
            seq[go, seq_len[go]] = core.build_input(state[go], ag)
            seq_len[go] += 1
            cont, binl = core.predict(seq[go, :int(seq_len[go].max())], seq_len[go])
            cand = core.decode(state[go], cont, binl)
            ok = core.in_bounds(cand)
            r = core.reward(state[go], cand)
            acc, bad = go[ok], go[~ok]
            state[acc] = cand[ok]
            rewards[acc, t] = r[ok]
            traj[acc, t + 1] = cand[ok]
            rewards[bad, t] = 0.0
            term[bad] = OOB
            alive[bad] = False
    return traj, rewards, term, time.time() - t0


def main(n=60, seed=123):
    core = ALPACACore(cohort_type="impaired")
    recs, n_steps, t_ref = run_original(core, n, seed)
    traj, rewards, term, t_fast = run_batched(core, recs)
    max_s, max_r, agree = 0.0, 0.0, 0
    for i, rec in enumerate(recs):
        ref = np.stack(rec["states"])
        k = ref.shape[0]
        max_s = max(max_s, float(np.max(np.abs(traj[i, :k] - ref) / (np.abs(ref) + 1.0))))
        rr = np.array(rec["rewards"])
        max_r = max(max_r, float(np.max(np.abs(rewards[i, :len(rr)] - rr))))
        agree += int(term[i] == rec["term"])
    out = {
        "n_patients": n, "n_steps": n_steps,
        "max_relative_state_diff": max_s,
        "max_reward_diff": max_r,
        "termination_agreement": f"{agree}/{n}",
        "terminations_original": {TERM_NAMES[c]: int(sum(r["term"] == c for r in recs)) for c in (TRUNC, OOB, CONSTRAINT)},
        "original_ms_per_step": round(1000 * t_ref / n_steps, 3),
        "batched_ms_per_patient_step": round(1000 * t_fast / n_steps, 3),
    }
    ok = max_s < 1e-4 and max_r < 1e-3 and agree == n
    out["result"] = "PASS" if ok else "FAIL"
    print(json.dumps(out, indent=2))
    dest = ROOT / "results" / "raw"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "equivalence_check.json").write_text(json.dumps(out, indent=2))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
