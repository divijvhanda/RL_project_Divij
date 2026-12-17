# Early exits and expensive biomarkers: PPO in the ALPACA Alzheimer's treatment simulator

Supplementary material for the BIOE70077 coursework paper by **[YOUR NAME] ([CID])**.
Online repository: **[GITHUB URL]** — submission corresponds to tag **`v1.0-submission`**.

## 1. Coursework task

Brady & Yeh (CHIL 2026) report that a PPO agent trained in ALPACA, a simulator of Alzheimer's disease
progression learned from ADNI data, gains far more memory score than no medication, a simple heuristic
and clinicians. The agent observes every simulated measurement, including cerebrospinal-fluid (CSF)
amyloid-β and tau (which need a lumbar puncture) and seven MRI volumes, which are costly and often
unavailable in routine care. We ask:

1. **Does the published result reproduce, and how is it achieved?** While reproducing it we found that the
   original episode rules let an agent end an episode early (an invalid medication choice costs −10 and
   stops the episode; an out-of-range predicted state stops it with reward 0). In a declining patient,
   stopping early can beat continuing.
2. **Does a PPO treatment policy need the expensive biomarkers?** We train PPO with parts of the state
   hidden (CSF, MRI, both, or everything except demographics) under rules that remove early exits,
   with matched budgets and five seeds per condition.

### Pre-specified hypotheses (written before the main runs; thresholds informed by one pilot seed)
- **H1** Under the original rules, trained PPO ends ≥ 25% of evaluation episodes through invalid actions.
- **H2** Under no-early-exit rules, hiding CSF, or hiding MRI, keeps ≥ 90% of full-observation PPO's
  improvement over no medication; seeing only cognition + demographics keeps ≥ 80%.
- **H3** (negative control) Seeing only demographics keeps < 50% of that improvement.

"Improvement kept" = (return of condition − return of no medication) / (return of full observation −
return of no medication), with returns measured on the same 1,000 patients over the full 11 years.
Exploratory: an *open-loop control* gives every patient, at every visit, the majority drug regimen of each
full-observation policy, to test whether the learned policies use the patient state at all.

## 2. What is inherited and what is ours

| Inherited, used unchanged | Ours |
|---|---|
| ALPACA-DT-Sim **0.1.2** (PyPI; github.com/nolanrbrady/ALPACA-RL): pretrained MoE-Transformer dynamics model, scalers, start-state model, bounds, reward, action rules | `src/alpaca_ablation/fast_env.py`: batched re-implementation of `ALPACAEnv.step` (~11× faster, numerically equivalent; checked by `scripts/01_verify_equivalence.py`) |
| Stable-Baselines3 2.9.2 PPO | The **no-early-exit rules** (invalid action → repaired to nearest valid action; out-of-range state → clipped to the ADNI bounds; all episodes run 22 steps) |
| PPO settings reported by Brady & Yeh (2×256 MLP, 500k steps, 4 parallel envs, input normalisation) | **Observation masking** (hidden features set to a constant, same network size), the experimental design, evaluation protocol, baselines re-implementation, open-loop control, analysis and figures |

See `NOTICE.md` for licences.

## 3. Installation (macOS / Linux, CPU only — no GPU needed)

```bash
cd alpaca_obs_ablation
python3 -m venv .venv            # Python 3.11–3.13
source .venv/bin/activate
pip install -r requirements.txt  # ~2 GB, mostly PyTorch
```
`scikit-learn==1.6.1` is required: the simulator's saved scalers were made with that version.
No dataset download is needed: the simulator ships inside the `ALPACA-DT-Sim` package. No ADNI data is used.

## 4. Running everything

All commands are run from this folder with the virtual environment active.

```bash
# 0. Quick check that the whole pipeline works (~3 min)
python scripts/run_all.py --smoke

# 1. Check the fast simulator against the original ALPACA environment (~1 min) -> PASS expected
python scripts/01_verify_equivalence.py

# 2. Non-learning baselines on the 1,000 evaluation patients (~1 min)
python scripts/02_eval_baselines.py

# 3. All training runs: 6 configurations x 5 seeds = 30 runs. Safe to stop and restart.
#    On a Mac, `caffeinate -i` stops the laptop sleeping during the run.
caffeinate -i python scripts/run_all.py --workers 4      # (Linux: drop `caffeinate -i`)

# 4. Tables and statistics -> results/tables/
python scripts/04_analyze.py

# 5. Figures -> figures/*.pdf
python scripts/05_make_figures.py
```

Run a single job: `PYTHONPATH=src python -m alpaca_ablation.train --config configs/no_csf.json --seed 3`

### Configurations (`configs/`)
| Config | Agent observes | Episode rules | Role |
|---|---|---|---|
| `full_original` | everything | original | **Baseline / reproduction** of Brady & Yeh |
| `full` | everything | no early exit | Control for the ablation |
| `no_csf` | all but CSF amyloid-β, tau | no early exit | Ablation |
| `no_mri` | all but 7 MRI volumes | no early exit | Ablation |
| `cog_demo` | memory + executive scores, age, sex, race | no early exit | Ablation (low-cost view) |
| `demo_only` | age, sex, race | no early exit | Negative control |

Shared settings are in `configs/base.json`: SB3 PPO defaults (lr 3e-4, n_steps 2048, batch 64, 10 epochs,
γ 0.99, GAE λ 0.95, clip 0.2, entropy 0), net 2×256, 500,000 steps, 4 parallel envs, observation
normalisation (VecNormalize), cohort "impaired" (MCI/AD starts), 6-month steps, 22-step (11-year) horizon.
Seeds: 0, 1, 2, 3, 4 for every configuration.

### Evaluation protocol
Every policy (and baseline) is evaluated on the **same 1,000 patients**, sampled once from ALPACA's
start-state model with seed 42 (`results/eval_starts_impaired_n1000_seed42.npy`), with a deterministic policy
(an action is taken when its probability > 0.5), under **both** rule sets. Learning curves use a separate
fixed set of 200 patients (seed 7) every 25,000 steps. The unit of replication is the training seed (n = 5).

## 5. Outputs
- `results/raw/<config>_seed<s>/`: `config.json`, `meta.json` (versions, hardware, time),
  `train_episodes.csv` (every training episode), `learning_curve.csv`,
  `final_eval_<rules>.npz` (per-patient returns, terminations, actions, state trajectories), model files.
- `results/raw/baseline_*/`, `results/raw/equivalence_check.json`, `results/raw/run_log.csv`.
- `results/tables/`: `summary_by_condition.csv`, `hypotheses.csv`, `fixed_regimen.csv`, `per_run.csv`,
  `numbers.json` (every number quoted in the paper), `table_main.tex`.
- `figures/fig1`–`fig6` (`.pdf` for the paper, `.png` previews).
Model files (`model.zip`, `vecnormalize.pkl`) are excluded from the zip to save space; they are in the
online repository's release `v1.0-submission`.

## 6. Runtime and hardware
Measured during development on one core of a cloud x86 CPU: ~430 environment steps/s, ~24 min per
500k-step run. Reported runs: **[FILL IN from results/tables/numbers.json → compute: machine, minutes per
run, total]** on **[e.g. MacBook Air M2, 8 GB, macOS 15]** with 4 parallel jobs.

## 7. Known limitations
- ALPACA is a learned, observational simulator: its "drug effects" are associations in ADNI, not causal
  effects, and nothing here is clinical evidence.
- The no-early-exit rules are one reasonable repair (clipping and action repair); other choices (e.g. a
  terminal penalty) could change absolute returns.
- PPO hyperparameters other than those reported by Brady & Yeh are SB3 defaults; we did no tuning, for
  any condition.
- Five seeds per condition limits power to detect small differences.
- Clinician behaviour-cloning baseline of the original paper is not reproduced: it needs raw ADNI data.

## 8. Generative AI and collaboration statement
[EDIT] I used Claude (Opus 5.5, Anthropic, https://claude.ai) to help choose the project, write and debug the
code, design the analysis and figures, and draft the paper text, and Google NotebookLM
(https://notebooklm.google.com) for literature search. I checked and ran all code myself. I confirm that the
submitted work is my own and that every reported result comes from my own logged runs in `results/raw/`.
Collaboration: [none / names and what was shared].

## 9. Citation
Brady, N., & Yeh, T. (2026). ALPACA: A Reinforcement Learning Environment for Medication Repurposing and
Treatment Optimization in Alzheimer's Disease. *Proc. CHIL*, PMLR 333:329–353. arXiv:2602.19298.
Raffin, A. et al. (2021). Stable-Baselines3: Reliable Reinforcement Learning Implementations. *JMLR* 22(268).
