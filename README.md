# Personalized and Trust-Aware Health Recommender

This repository contains code accompanying our paper:

**“Personalized and Trust-Aware Health Recommendation Policies for a Construction Workplace”**

Atefeh Mollabagher, Yogesh Gautam, Houtan Jebelli, and Parinaz Naghizadeh.

The paper studies a trust-aware health recommender system in which the recommender selects a recommendation triggering threshold and recommendation frequency. We compare a short-horizon analytical policy with a long-horizon DQN-based policy.

## Repository organization

The repository separates the paper experiments from the interactive demo:

```text
app.py                     # Streamlit entry point

demo/
    analytic.py             # analytical helper used by the demo
    training.py             # lightweight DQN training helper used by the demo
    presets.py              # demo parameter preset

recsim_pt/
    health/
        env_health_discrete.py
    rs/
        dqn_health_discrete.py

paper_experiments/
    train_health_dqn_discrete_user_grid.py
    eval_dqn_policy_maps_user_grid.py
    run_analytic_policy_maps.py

```

The files under `paper_experiments/` are kept separate from the Streamlit utilities so that the paper experiment setup is easy to identify. The low-level health/trust environment and DQN implementation under `recsim_pt/` are shared by both.

## Installation

Python 3.10 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Interactive demo

The interactive Streamlit demo is available at:

https://personalized-trust-aware-health-recommender.streamlit.app/

You can also run it locally:

```bash
streamlit run app.py
```

The demo allows you to vary the model parameters and user type, evaluate the short-horizon analytical policy, and train a user-specific DQN interactively.

## Paper experiments

The main numerical setting is

```text
H_bar = 1
kappa_1 = 0.7
kappa_2 = 1.2
lambda = 0.5
delta_P = 0.2
gamma = 0.95
T = 30
```

with DQN action space

```text
eta in {0.1, 0.2, ..., 0.9}
f   in {0, 0.25, 0.5, 0.75, 1}
```

Run the paper scripts from the repository root. For example:

```bash
python paper_experiments/run_analytic_policy_maps.py
python paper_experiments/train_health_dqn_discrete_user_grid.py
python paper_experiments/eval_dqn_policy_maps_user_grid.py
```

## Paper

arXiv link: to be added.

## Citation

If you use this code, please cite the accompanying paper:

> Atefeh Mollabagher, Yogesh Gautam, Houtan Jebelli, and Parinaz Naghizadeh,  
> “Personalized and Trust-Aware Health Recommendation Policies for a Construction Workplace,” 2026.
