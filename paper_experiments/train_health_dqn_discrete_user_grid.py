from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import random
import itertools
import numpy as np
import torch

from recsim_pt.health.env_health_discrete import (
    HealthTrustDiscreteEnv,
    HealthEnvParams,
    HealthUserType,
)
from recsim_pt.rs.dqn_health_discrete import DQNHealthDiscrete

CONFIG = {
    # saving
    "output_dir": "foutputs_user_grid",
    "base_tag": "fdisc_usergrid",

    # reproducibility
    "seed": 0,
    "seeds": [0, 1, 2],

    # environment parameters
    "H_bar": 1.0,
    "kappa1": 0.7,
    "kappa2": 1.2,
    "lam": 0.5,
    "delta_P": 0.2,
    "gamma_env": 0.95,
    "max_steps": 30,
    "horizon_lookahead": 30,

    # RL hyperparameters
    "n_episodes": 1000,
    "updates_per_episode": 30,
    "lr": 1e-3,
    "gamma_rl": 0.95,
    "tau": 0.01,
    "batch_size": 128,
    "buffer_capacity": 100_000,

    # exploration
    "eps_start": 0.4,
    "eps_end": 0.05,

    # action grid
    "eta_grid": [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    "f_grid": [0, 0.25, 0.50, 0.75, 1],

    # training grid over user types
    "delta_T_vals": np.linspace(0.0, 1.0, 11),
    "delta_H_vals": np.linspace(0.0, 1.0, 11),


    # initial state during training
    "initial_state_mode": "random",
}



def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



def sample_initial_state(H_bar: float):
    H0 = np.random.uniform(0.0, H_bar)
    T0 = np.random.uniform(0.0, 1.0)
    return float(H0), float(T0)


def get_initial_state(config: dict):
    if config["initial_state_mode"] == "fixed":
        return (
            float(config["fixed_initial_state"]["H0"]),
            float(config["fixed_initial_state"]["T0"]),
        )
    elif config["initial_state_mode"] == "random":
        return sample_initial_state(config["H_bar"])
    else:
        raise ValueError(f"Unknown initial_state_mode: {config['initial_state_mode']}")



def build_action_grid(config: dict):
    return list(itertools.product(config["eta_grid"], config["f_grid"]))


def build_checkpoint_name(base_tag: str, delta_T: float, delta_H: float, seed: int = None) -> str:
    if seed is None:
        return f"health_dqn_discrete_{base_tag}_dt_{delta_T:.3f}_dh_{delta_H:.3f}.pt"
    return f"health_dqn_discrete_{base_tag}_dt_{delta_T:.3f}_dh_{delta_H:.3f}_seed{seed}.pt"




def train_one_user_type(config: dict, delta_T: float, delta_H: float, seed: int = None):
    if seed is None:
        seed = config["seed"]
    set_seed(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    params = HealthEnvParams(
        H_bar=config["H_bar"],
        kappa1=config["kappa1"],
        kappa2=config["kappa2"],
        lam=config["lam"],
        delta_P=config["delta_P"],
        gamma=config["gamma_env"],
        horizon_lookahead=config["horizon_lookahead"],
        max_steps=config["max_steps"],
    )

    action_grid = build_action_grid(config)
    env = HealthTrustDiscreteEnv(params=params, action_grid=action_grid, seed=seed)

    agent = DQNHealthDiscrete(
        state_dim=2,
        n_actions=len(action_grid),
        lr=config["lr"],
        gamma=config["gamma_rl"],
        tau=config["tau"],
        batch_size=config["batch_size"],
        buffer_capacity=config["buffer_capacity"],
        device=device,
    )

    user_type = HealthUserType(
        delta_T=float(delta_T),
        delta_H=float(delta_H),
    )

    n_episodes = config["n_episodes"]
    updates_per_episode = config["updates_per_episode"]
    eps_start = config["eps_start"]
    eps_end = config["eps_end"]
    decay_rate = (eps_end / eps_start) ** (1 / max(n_episodes - 1, 1))
    reward_curve = []
    loss_curve = []

    for ep in range(n_episodes):
        H0, T0 = get_initial_state(config)
        state = env.reset(H0=H0, T0=T0, user_type=user_type)

        eps = max(eps_end, eps_start * (decay_rate ** ep))

        ep_reward = 0.0
        done = False

        while not done:
            action_idx = agent.select_action(state, eps=eps)
            next_state, reward, done, info = env.step(action_idx)

            agent.push_transition(state, action_idx, reward, next_state, done)

            state = next_state
            ep_reward += reward

        for _ in range(updates_per_episode):
            loss = agent.update()
            if loss is not None:
                loss_curve.append(loss)

        reward_curve.append(ep_reward)

        if (ep + 1) % 100 == 0:
            avg_reward = np.mean(reward_curve[-100:])
            print(
                f"[delta_T={delta_T:.3f}, delta_H={delta_H:.3f}] "
                f"Episode {ep+1:4d} | avg reward (last 100): {avg_reward:.4f}"
            )

    os.makedirs(config["output_dir"], exist_ok=True)

    # Include the seed in checkpoint names for additional-seed runs.
    seed_tag = None if seed == config.get("seed") else seed
    ckpt_name = build_checkpoint_name(config["base_tag"], delta_T, delta_H, seed=seed_tag)
    ckpt_path = os.path.join(config["output_dir"], ckpt_name)

    torch.save(
        {
            "q_net_state_dict": agent.q_net.state_dict(),
            "params": params.__dict__,
            "config": config,
            "action_grid": action_grid,
            "trained_user_type": {
                "delta_T": float(delta_T),
                "delta_H": float(delta_H),
            },
            "seed": seed,
        },
        ckpt_path,
    )

    rewards_name = ckpt_name.replace(".pt", "_rewards.npy")
    losses_name = ckpt_name.replace(".pt", "_losses.npy")

    np.save(os.path.join(config["output_dir"], rewards_name), np.array(reward_curve, dtype=np.float32))
    np.save(os.path.join(config["output_dir"], losses_name), np.array(loss_curve, dtype=np.float32))

    print(f"Saved: {ckpt_path}")



def train_all_user_types(config: dict):
    delta_T_vals = config["delta_T_vals"]
    delta_H_vals = config["delta_H_vals"]
    seeds = config.get("seeds", [config["seed"]])

    total = len(delta_T_vals) * len(delta_H_vals) * len(seeds)
    cnt = 0

    for seed in seeds:
        for delta_T in delta_T_vals:
            for delta_H in delta_H_vals:
                cnt += 1
                print("\n" + "=" * 70)
                print(
                    f"Training {cnt}/{total}: "
                    f"delta_T={delta_T:.3f}, delta_H={delta_H:.3f}, seed={seed}"
                )
                train_one_user_type(config, float(delta_T), float(delta_H), seed=seed)


if __name__ == "__main__":
    train_all_user_types(CONFIG)
