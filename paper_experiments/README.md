# Paper experiments

These scripts are kept separate from the Streamlit demo. They use the shared
model and DQN implementation under `recsim_pt/`.

Run them from the repository root.

- `train_health_dqn_discrete_user_grid.py`: trains one user-specific DQN per user type.
- `eval_dqn_policy_maps_user_grid.py`: loads the trained checkpoints and produces the RL policy and reward maps.
- `run_analytic_policy_maps.py`: evaluates the short-horizon analytical policy and its rollout reward map.

The scripts use the paper setting `H_bar=1`, `kappa1=0.7`, `kappa2=1.2`,
`lambda=0.5`, `delta_P=0.2`, `gamma=0.95`, horizon `30`, and the discrete
action grid used in the manuscript.
