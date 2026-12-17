"""Batched, numpy re-implementation of ALPACAEnv.step (ALPACA-DT-Sim 0.1.2).

WHAT IS INHERITED: the pretrained MoE-Transformer dynamics model, the scalers,
the variable bounds, the initial-state Gaussian mixtures, the reward definition
and the action constraints all come unchanged from the ALPACA-DT-Sim package
(Brady & Yeh, CHIL 2026; MIT licence). They are loaded through the package's
own ArtifactLoader / InitialStateSampler.

WHAT IS OURS: the original environment steps one patient at a time through
pandas, which costs ~12 ms/step on a laptop CPU. This module performs the same
computation for N patients at once with numpy, and runs the transformer on a
right-padded batch. Because the model is used in eval mode with a causal
attention mask, padding positions after a patient's last visit cannot affect
that patient's prediction, so each patient's output is the same as in the
original single-patient environment. scripts/01_verify_equivalence.py checks
this numerically against ALPACAEnv.

It also adds observation masking (our contribution): the agent can be given a
reduced view of the patient state, while the simulator always evolves the full
state. Masked features are replaced by a constant, so every condition uses a
network of the same size.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")

from ALPACA_DT_Sim.alpaca_env import ALPACAEnv  # noqa: E402
from ALPACA_DT_Sim.env_constants import DEFAULT_MAX_EPISODE_LENGTH  # noqa: E402

import gymnasium as gym  # noqa: E402
from stable_baselines3.common.vec_env.base_vec_env import VecEnv  # noqa: E402

# Termination codes used in logs
TRUNC, OOB, CONSTRAINT = 0, 1, 2
TERM_NAMES = {TRUNC: "horizon", OOB: "out_of_bounds", CONSTRAINT: "constraint"}


class ALPACACore:
    """Holds the inherited artifacts and implements a vectorised transition."""

    def __init__(self, cohort_type: str = "impaired", time_delta_months: float = 6.0):
        torch.set_num_threads(1)
        # Build the original env once on CPU purely to reuse its validated artifacts.
        ref = ALPACAEnv(cohort_type=cohort_type, time_delta_months=time_delta_months)
        ref.device = torch.device("cpu")
        ref.model = ref.model.to("cpu").eval()
        self.ref = ref
        self.model = ref.model
        self.cohort_type = cohort_type
        self.obs_cols: List[str] = list(ref.observation_cols)
        self.act_cols: List[str] = list(ref.action_cols)
        self.in_cols: List[str] = list(ref.model_input_cols)
        self.cont_out: List[str] = list(ref.model_cont_output_cols)
        self.bin_out: List[str] = list(ref.model_binary_output_cols)
        self.n_obs, self.n_act, self.n_in = len(self.obs_cols), len(self.act_cols), len(self.in_cols)
        self.no_med_idx = int(ref._no_med_idx)
        self.dt = float(time_delta_months)
        self.max_len = DEFAULT_MAX_EPISODE_LENGTH
        self.reward_metric = ref.reward_metric
        self.mem_idx = self.obs_cols.index(self.reward_metric)
        self.age_idx = self.obs_cols.index("subject_age")

        # --- input assembly: model_input = [obs..., actions..., next_visit_months] in schema order
        obs_pos = {c: i for i, c in enumerate(self.obs_cols)}
        act_pos = {c: i for i, c in enumerate(self.act_cols)}
        self.in_from_obs = np.array([obs_pos.get(c, -1) for c in self.in_cols])
        self.in_from_act = np.array([act_pos.get(c, -1) for c in self.in_cols])
        self.in_is_delta = np.array([c == ref.delta_col for c in self.in_cols])
        # scaling of inputs (intersection with scaler_X feature names), as in manage_state_scaling
        sx = ref.scaler_X
        names = {c: j for j, c in enumerate(sx.feature_names_in_)}
        self.in_mean = np.zeros(self.n_in)
        self.in_scale = np.ones(self.n_in)
        for k, c in enumerate(self.in_cols):
            if c in names:
                j = names[c]
                self.in_mean[k] = float(sx.mean_[j]) if sx.with_mean else 0.0
                s = float(sx.scale_[j]) if sx.with_std else 1.0
                self.in_scale[k] = s if s != 0.0 else 1.0
        # --- output decoding
        sy = ref.scaler_y
        ynames = {c: j for j, c in enumerate(sy.feature_names_in_)}
        self.cont_obs_idx = np.array([obs_pos[c] for c in self.cont_out])
        self.out_mean = np.array([float(sy.mean_[ynames[c]]) if c in ynames else 0.0 for c in self.cont_out])
        self.out_scale = np.array([float(sy.scale_[ynames[c]]) if c in ynames else 1.0 for c in self.cont_out])
        self.bin_groups: List[np.ndarray] = []  # indices into bin_out
        grouped = set()
        for cols in ref.y_categorical_groups.values():
            idx = [self.bin_out.index(c) for c in cols if c in self.bin_out]
            if idx:
                self.bin_groups.append(np.array(idx))
                grouped.update(idx)
        self.bin_ungrouped = np.array([i for i in range(len(self.bin_out)) if i not in grouped], dtype=int)
        self.bin_obs_idx = np.array([obs_pos[c] for c in self.bin_out])
        # --- bounds (with the package's tolerance rule)
        vb = ref.variable_bounds
        self.lo = np.full(self.n_obs, -np.inf)
        self.hi = np.full(self.n_obs, np.inf)
        for i, c in enumerate(self.obs_cols):
            if c in vb.index:
                lo, hi = float(vb.loc[c, "lower_bound"]), float(vb.loc[c, "upper_bound"])
                tol = max(1e-6, 1e-6 * max(abs(lo), abs(hi), 1.0))
                self.lo[i], self.hi[i] = lo - tol, hi + tol
        # --- reward constants (RewardCalculator)
        rxx = float(np.clip(ref.reliability_rxx, 0.0, 0.999999))
        self.s_diff = float(np.sqrt(2.0 * (1.0 - rxx)))
        self.sampler = ref.initial_state_sampler

    # ------------------------------------------------------------------
    def sample_start(self, rng: np.random.Generator) -> np.ndarray:
        return self.sampler.sample(self.cohort_type, np_random=rng).astype(np.float64)

    def build_input(self, obs: np.ndarray, act: np.ndarray) -> np.ndarray:
        """obs (B, n_obs), act (B, n_act) -> scaled model input rows (B, n_in) float32."""
        B = obs.shape[0]
        x = np.zeros((B, self.n_in), dtype=np.float64)
        m = self.in_from_obs >= 0
        x[:, m] = obs[:, self.in_from_obs[m]]
        m = self.in_from_act >= 0
        x[:, m] = act[:, self.in_from_act[m]]
        x[:, self.in_is_delta] = self.dt
        # original casts to float32 before and after scaling
        x = x.astype(np.float32).astype(np.float64)
        x = (x - self.in_mean) / self.in_scale
        return x.astype(np.float32)

    @torch.no_grad()
    def predict(self, seqs: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """seqs (B, L, n_in) right-padded; returns cont (B, n_cont) scaled and bin logits at last real step."""
        L = seqs.shape[1]
        x = torch.from_numpy(seqs)
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
        pc, pb = self.model(x, attn_mask=mask)
        idx = torch.from_numpy(lengths - 1).long()
        ar = torch.arange(seqs.shape[0])
        return pc[ar, idx].numpy().astype(np.float64), pb[ar, idx].numpy().astype(np.float64)

    def decode(self, obs: np.ndarray, cont: np.ndarray, bin_logits: np.ndarray) -> np.ndarray:
        nxt = obs.copy()
        cont_un = (cont * self.out_scale + self.out_mean).astype(np.float32).astype(np.float64)
        nxt[:, self.cont_obs_idx] = cont_un
        probs = 1.0 / (1.0 + np.exp(-bin_logits))
        for g in self.bin_groups:
            win = np.argmax(probs[:, g], axis=1)
            onehot = np.zeros((obs.shape[0], len(g)))
            onehot[np.arange(obs.shape[0]), win] = 1.0
            nxt[:, self.bin_obs_idx[g]] = onehot
        if len(self.bin_ungrouped):
            nxt[:, self.bin_obs_idx[self.bin_ungrouped]] = np.round(probs[:, self.bin_ungrouped])
        nxt[:, self.age_idx] = (obs[:, self.age_idx] + self.dt / 12.0).astype(np.float32)
        return nxt

    def in_bounds(self, s: np.ndarray) -> np.ndarray:
        ok = np.isfinite(s) & (s >= self.lo) & (s <= self.hi)
        return ok.all(axis=1)

    def reward(self, prev: np.ndarray, nxt: np.ndarray) -> np.ndarray:
        d = nxt[:, self.mem_idx] - prev[:, self.mem_idx]
        return np.clip(10.0 * d / self.s_diff, -10.0, 10.0)

    def constraint_violation(self, act: np.ndarray) -> np.ndarray:
        nomed = act[:, self.no_med_idx] == 1
        return (nomed & (act.sum(axis=1) > 1)) | (act.sum(axis=1) == 0)

    # ---- 'no_early_exit' rules (OUR MODIFICATION; see README) ----------------
    def repair_actions(self, act: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map invalid medication vectors to the nearest valid one instead of ending the episode.
        'No Medication' combined with drugs -> drop 'No Medication'; nothing selected -> 'No Medication'."""
        a = act.copy()
        viol = self.constraint_violation(a)
        both = (a[:, self.no_med_idx] == 1) & (a.sum(axis=1) > 1)
        a[both, self.no_med_idx] = 0
        a[a.sum(axis=1) == 0, self.no_med_idx] = 1
        return a, viol

    def clip_state(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Clip a predicted state to the ADNI bounds instead of ending the episode."""
        ok = self.in_bounds(s)
        lo = np.where(np.isfinite(self.lo), self.lo, -np.inf)
        hi = np.where(np.isfinite(self.hi), self.hi, np.inf)
        return np.clip(np.nan_to_num(s, nan=0.0), lo, hi), ~ok


# ----------------------------------------------------------------------
FEATURE_GROUPS: Dict[str, List[str]] = {
    "cognition": ["ADNI_MEM", "ADNI_EF2"],
    "csf": ["ABETA", "TAU_data"],
    "mri": ["Ventricles", "Hippocampus", "WholeBrain", "Entorhinal", "Fusiform", "MidTemp", "ICV"],
    "demographics": ["subject_age", "PTGENDER_Female", "PTGENDER_Male", "PTRACCAT_Am Indian/Alaskan",
                     "PTRACCAT_Asian", "PTRACCAT_Black", "PTRACCAT_Hawaiian/Other PI",
                     "PTRACCAT_More than one", "PTRACCAT_Unknown", "PTRACCAT_White"],
}


def visible_mask(obs_cols: Sequence[str], visible_groups: Sequence[str]) -> np.ndarray:
    vis = set()
    for g in visible_groups:
        vis.update(FEATURE_GROUPS[g])
    unknown = set(obs_cols) - set().union(*FEATURE_GROUPS.values())
    if unknown:
        raise ValueError(f"Observation columns not assigned to a group: {unknown}")
    return np.array([c in vis for c in obs_cols])


class BatchedALPACAVecEnv(VecEnv):
    """SB3 VecEnv running N ALPACA patients in lock-step with one model call per step.

    Semantics follow ALPACAEnv.step exactly, including: constraint violation -> reward -10,
    terminated, state unchanged; out-of-bounds next state -> reward 0, terminated, state unchanged;
    truncation after 22 steps. Auto-reset follows SB3 conventions (terminal_observation in info).
    """

    def __init__(self, core: ALPACACore, n_envs: int, seed: int, visible_groups: Sequence[str],
                 fill_values: Optional[np.ndarray] = None, rules: str = "original"):
        if rules not in ("original", "no_early_exit"):
            raise ValueError(f"unknown rules '{rules}'")
        self.rules = rules
        self.core = core
        self.vis = visible_mask(core.obs_cols, visible_groups)
        # Masked features are replaced by a fixed constant (cohort mean of the start distribution),
        # so their normalised value carries no information.
        self.fill = fill_values if fill_values is not None else np.zeros(core.n_obs)
        obs_space = core.ref.observation_space
        act_space = gym.spaces.MultiBinary(core.n_act)
        super().__init__(n_envs, obs_space, act_space)
        self.rngs = [np.random.default_rng([seed, i]) for i in range(n_envs)]
        self.state = np.zeros((n_envs, core.n_obs))
        self.seq = np.zeros((n_envs, core.max_len, core.n_in), dtype=np.float32)
        self.seq_len = np.zeros(n_envs, dtype=int)
        self.t = np.zeros(n_envs, dtype=int)
        self.ep_ret = np.zeros(n_envs)
        self.ep_actions = np.zeros((n_envs, core.n_act))
        self.ep_repairs = np.zeros(n_envs)
        self.ep_clips = np.zeros(n_envs)
        self._actions = None
        self.episode_log: List[dict] = []  # one row per finished episode

    # -- helpers
    def agent_obs(self, s: np.ndarray) -> np.ndarray:
        o = s.copy()
        o[:, ~self.vis] = self.fill[~self.vis]
        return o.astype(np.float32)

    def _reset_env(self, i: int):
        self.state[i] = self.core.sample_start(self.rngs[i])
        self.seq_len[i] = 0
        self.t[i] = 0
        self.ep_ret[i] = 0.0
        self.ep_actions[i] = 0.0
        self.ep_repairs[i] = 0.0
        self.ep_clips[i] = 0.0

    # -- VecEnv API
    def reset(self):
        for i in range(self.num_envs):
            self._reset_env(i)
        return self.agent_obs(self.state)

    def step_async(self, actions):
        self._actions = np.asarray(actions).reshape(self.num_envs, self.core.n_act).astype(np.int64)

    def step_wait(self):
        core, a = self.core, self._actions
        N = self.num_envs
        rew = np.zeros(N)
        done = np.zeros(N, dtype=bool)
        code = np.full(N, -1)
        nxt = self.state.copy()

        if self.rules == "no_early_exit":
            a, repaired = core.repair_actions(a)
            self.ep_repairs += repaired
            viol = np.zeros(N, dtype=bool)
        else:
            viol = core.constraint_violation(a)
        rew[viol] = -10.0
        done[viol] = True
        code[viol] = CONSTRAINT

        go = np.where(~viol)[0]
        if len(go):
            self.t[go] += 1
            rows = core.build_input(self.state[go], a[go])
            self.seq[go, self.seq_len[go]] = rows
            self.seq_len[go] += 1
            L = int(self.seq_len[go].max())
            cont, binl = core.predict(self.seq[go, :L], self.seq_len[go])
            cand = core.decode(self.state[go], cont, binl)
            if self.rules == "no_early_exit":
                cand, clipped = core.clip_state(cand)
                self.ep_clips[go] += clipped
            ok = core.in_bounds(cand)
            r = core.reward(self.state[go], cand)
            # in-bounds: accept transition
            acc = go[ok]
            nxt[acc] = cand[ok]
            rew[acc] = r[ok]
            trunc = acc[self.t[acc] >= core.max_len]
            done[trunc] = True
            code[trunc] = TRUNC
            # out-of-bounds: terminate with zero reward, state unchanged
            bad = go[~ok]
            rew[bad] = 0.0
            done[bad] = True
            code[bad] = OOB

        self.state = nxt
        self.ep_ret += rew
        self.ep_actions += a
        obs = self.agent_obs(self.state)
        infos = [{} for _ in range(N)]
        for i in np.where(done)[0]:
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = bool(code[i] == TRUNC)
            ep_len = int(self.t[i] + (1 if code[i] == CONSTRAINT else 0))
            infos[i]["episode"] = {"r": float(self.ep_ret[i]), "l": ep_len}
            self.episode_log.append({
                "return": float(self.ep_ret[i]), "length": ep_len,
                "termination": TERM_NAMES[int(code[i])],
                "final_mem": float(self.state[i, core.mem_idx]),
                "repairs": int(self.ep_repairs[i]), "clips": int(self.ep_clips[i]),
                "action_rate": (self.ep_actions[i] / max(ep_len, 1)).tolist(),
            })
            self._reset_env(i)
            obs[i] = self.agent_obs(self.state[i:i + 1])[0]
        return obs, rew.astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def seed(self, seed=None):
        return [None] * self.num_envs


def rollout_fixed_starts(core: ALPACACore, starts: np.ndarray, policy_fn, vis: np.ndarray,
                         fill: np.ndarray, rules: str = "original") -> dict:
    """Evaluate a policy from fixed start states (no auto-reset), all patients in one batch.

    policy_fn(agent_obs (B, n_obs) float32, full_state (B, n_obs)) -> actions (B, n_act) int.
    Returns per-patient arrays: return, length, termination, final_mem, action counts,
    and the full state trajectory (B, 23, n_obs) with NaN after termination.
    """
    B = starts.shape[0]
    state = starts.astype(np.float64).copy()
    seq = np.zeros((B, core.max_len, core.n_in), dtype=np.float32)
    seq_len = np.zeros(B, dtype=int)
    alive = np.ones(B, dtype=bool)
    ret = np.zeros(B)
    length = np.zeros(B, dtype=int)
    term = np.full(B, TRUNC)
    act_counts = np.zeros((B, core.n_act))
    traj = np.full((B, core.max_len + 1, core.n_obs), np.nan)
    traj[:, 0] = state
    rewards = np.full((B, core.max_len), np.nan)
    repairs = np.zeros(B, dtype=int)
    clips = np.zeros(B, dtype=int)
    actions = np.full((B, core.max_len, core.n_act), -1, dtype=np.int8)  # -1 = no decision (episode over)
    for t in range(core.max_len):
        idx = np.where(alive)[0]
        if len(idx) == 0:
            break
        o = state[idx].copy()
        o[:, ~vis] = fill[~vis]
        a = np.asarray(policy_fn(o.astype(np.float32), state[idx])).astype(np.int64)
        length[idx] += 1
        if rules == "no_early_exit":
            a, rep = core.repair_actions(a)
            repairs[idx] += rep
            viol = np.zeros(len(idx), dtype=bool)
        else:
            viol = core.constraint_violation(a)
        act_counts[idx] += a
        actions[idx, t] = a
        vi = idx[viol]
        ret[vi] += -10.0
        rewards[vi, t] = -10.0
        term[vi] = CONSTRAINT
        alive[vi] = False
        go = idx[~viol]
        ag = a[~viol]
        if len(go):
            seq[go, seq_len[go]] = core.build_input(state[go], ag)
            seq_len[go] += 1
            L = int(seq_len[go].max())
            cont, binl = core.predict(seq[go, :L], seq_len[go])
            cand = core.decode(state[go], cont, binl)
            if rules == "no_early_exit":
                cand, cl = core.clip_state(cand)
                clips[go] += cl
            ok = core.in_bounds(cand)
            r = core.reward(state[go], cand)
            acc, bad = go[ok], go[~ok]
            state[acc] = cand[ok]
            ret[acc] += r[ok]
            rewards[acc, t] = r[ok]
            traj[acc, t + 1] = cand[ok]
            rewards[bad, t] = 0.0
            term[bad] = OOB
            alive[bad] = False
    return {"return": ret, "length": length, "termination": term,
            "final_mem": state[:, core.mem_idx], "action_counts": act_counts,
            "trajectory": traj, "rewards": rewards, "repairs": repairs, "clips": clips,
            "actions": actions}
