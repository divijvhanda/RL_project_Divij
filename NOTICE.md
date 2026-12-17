# Licence and attribution for reused material

| Component | Source | Licence | How it is used here |
|---|---|---|---|
| ALPACA simulator, pretrained MoE-Transformer, scalers, start-state model, reward and action rules | ALPACA-DT-Sim 0.1.2 (PyPI), github.com/nolanrbrady/ALPACA-RL — Brady, N. & Yeh, T., *ALPACA: A Reinforcement Learning Environment for Medication Repurposing and Treatment Optimization in Alzheimer's Disease*, CHIL 2026, PMLR 333:329–353, arXiv:2602.19298 | MIT | Installed from PyPI, unmodified. `src/alpaca_ablation/fast_env.py` loads its artifacts and re-implements its step function in batched form (verified equivalent by `scripts/01_verify_equivalence.py`). |
| PPO implementation | Stable-Baselines3 2.9.2 (Raffin et al., JMLR 2021) | MIT | Used unchanged. |
| Underlying patient data | ADNI (via the ALPACA authors' trained model) | ADNI Data Use Agreement | No ADNI data is included or accessed; only the publicly released trained simulator is used. |

All other code in this folder is original to this project and released under the MIT licence (see LICENSE).
