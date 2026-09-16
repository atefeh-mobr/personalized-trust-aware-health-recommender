from __future__ import annotations

from dataclasses import dataclass
from typing import List
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: float


class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.capacity = capacity
        self.buffer: List[Transition] = []
        self.pos = 0

    def push(self, transition: Transition) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)

        states = torch.tensor(np.array([b.state for b in batch]), dtype=torch.float32)
        actions = torch.tensor(np.array([b.action for b in batch]), dtype=torch.long).unsqueeze(-1)
        rewards = torch.tensor(np.array([b.reward for b in batch]), dtype=torch.float32).unsqueeze(-1)
        next_states = torch.tensor(np.array([b.next_state for b in batch]), dtype=torch.float32)
        dones = torch.tensor(np.array([b.done for b in batch]), dtype=torch.float32).unsqueeze(-1)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class DQNHealthDiscrete:
    def __init__(
        self,
        state_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.01,
        batch_size: int = 128,
        buffer_capacity: int = 100_000,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.n_actions = n_actions

        self.q_net = QNetwork(state_dim, n_actions).to(self.device)
        self.q_target = QNetwork(state_dim, n_actions).to(self.device)
        self.q_target.load_state_dict(self.q_net.state_dict())

        self.optim = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.replay = ReplayBuffer(capacity=buffer_capacity)

    def select_action(self, state: np.ndarray, eps: float = 0.1) -> int:
        if np.random.rand() < eps:
            return np.random.randint(self.n_actions)

        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(s)
        return int(torch.argmax(q_vals, dim=1).item())

    def q_values(self, state: np.ndarray) -> np.ndarray:
        """Return Q-values for all discrete actions at a given state."""
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.q_net(s)
        return q_vals.cpu().numpy()[0]

    def push_transition(self, state, action, reward, next_state, done):
        self.replay.push(
            Transition(
                state=np.asarray(state, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32),
                done=float(done),
            )
        )

    def update(self):
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q_current = self.q_net(states).gather(1, actions)

        with torch.no_grad():
            next_actions = torch.argmax(self.q_net(next_states), dim=1, keepdim=True)
            q_next = self.q_target(next_states).gather(1, next_actions)
            q_target = rewards + self.gamma * (1.0 - dones) * q_next

        loss = F.mse_loss(q_current, q_target)

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
        self.optim.step()

        self._soft_update()

        return float(loss.item())

    def _soft_update(self):
        for p, tp in zip(self.q_net.parameters(), self.q_target.parameters()):
            tp.data.copy_(self.tau * p.data + (1.0 - self.tau) * tp.data)