from __future__ import annotations

import itertools
import random
import numpy as np
import torch

from recsim_pt.health.env_health_discrete import (
    HealthTrustDiscreteEnv,
    HealthEnvParams,
    HealthUserType,
)
from recsim_pt.rs.dqn_health_discrete import DQNHealthDiscrete


def build_action_grid(eta_grid, f_grid):
    return [(float(eta), float(f)) for eta, f in itertools.product(eta_grid, f_grid)]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_single_user(
    *,
    params: HealthEnvParams,
    user_type: HealthUserType,
    eta_grid,
    f_grid,
    n_episodes: int = 200,
    updates_per_episode: int = 30,
    lr: float = 1e-3,
    gamma_rl: float | None = None,
    tau: float = 0.01,
    batch_size: int = 128,
    buffer_capacity: int = 100_000,
    eps_start: float = 0.4,
    eps_end: float = 0.05,
    seed: int = 0,
    device: str = "cpu",
):
    """Train one user-specific DQN for the interactive demo.

    This helper is intentionally lightweight. The paper-grid training script is
    kept separately under ``paper_experiments/``.
    """
    set_seed(seed)
    action_grid = build_action_grid(eta_grid, f_grid)
    env = HealthTrustDiscreteEnv(params=params, action_grid=action_grid, seed=seed)
    agent = DQNHealthDiscrete(
        state_dim=2,
        n_actions=len(action_grid),
        lr=lr,
        gamma=params.gamma if gamma_rl is None else gamma_rl,
        tau=tau,
        batch_size=batch_size,
        buffer_capacity=buffer_capacity,
        device=device,
    )

    decay_rate = (eps_end / eps_start) ** (1 / max(n_episodes - 1, 1))
    reward_curve = []
    loss_curve = []

    for ep in range(int(n_episodes)):
        H0 = float(np.random.uniform(0.0, params.H_bar))
        T0 = float(np.random.uniform(0.0, 1.0))
        state = env.reset(H0=H0, T0=T0, user_type=user_type)
        eps = max(eps_end, eps_start * (decay_rate ** ep))
        ep_reward = 0.0
        done = False

        while not done:
            action_idx = agent.select_action(state, eps=eps)
            next_state, reward, done, _ = env.step(action_idx)
            agent.push_transition(state, action_idx, reward, next_state, done)
            state = next_state
            ep_reward += reward

        for _ in range(int(updates_per_episode)):
            loss = agent.update()
            if loss is not None:
                loss_curve.append(loss)

        reward_curve.append(ep_reward)

    return {
        "agent": agent,
        "action_grid": action_grid,
        "reward_curve": np.asarray(reward_curve, dtype=np.float32),
        "loss_curve": np.asarray(loss_curve, dtype=np.float32),
    }


def greedy_action(agent, action_grid, *, DeltaH_t: float, T_t: float):
    state = np.array([DeltaH_t, T_t], dtype=np.float32)
    q_vals = agent.q_values(state)
    idx = int(np.argmax(q_vals))
    eta, f = action_grid[idx]
    return {
        "action_idx": idx,
        "eta": eta,
        "f": f,
        "q_values": q_vals,
        "q": float(q_vals[idx]),
    }
