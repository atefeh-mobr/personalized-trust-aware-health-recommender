from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, List
import numpy as np


@dataclass
class HealthUserType:
    delta_T: float
    delta_H: float


@dataclass
class HealthEnvParams:
    H_bar: float = 1.0
    kappa1: float = 0.8
    kappa2: float = 1.1
    lam: float = 0.5
    delta_P: float = 0.3
    gamma: float = 0.95
    horizon_lookahead: int = 30
    max_steps: int = 30


class HealthTrustDiscreteEnv:
    """
    Observation:
        [DeltaH_t, T_t]

    The user type (delta_T, delta_H) is fixed for an episode and is not
    included in the DQN observation.

    Action:
        integer index into action_grid, where each action is a pair (eta, f)
    """

    def __init__(
        self,
        params: HealthEnvParams,
        action_grid: List[Tuple[float, float]],
        seed: int = 0,
    ):
        self.params = params
        self.action_grid = action_grid
        self.rng = np.random.default_rng(seed)

        self.user_type: HealthUserType | None = None
        self.t = 0
        self.H_t = None
        self.T_t = None

    def reset(
        self,
        *,
        H0: float,
        T0: float,
        user_type: HealthUserType,
    ) -> np.ndarray:
        self.user_type = user_type
        self.t = 0
        self.H_t = float(np.clip(H0, 0.0, self.params.H_bar))
        self.T_t = float(np.clip(T0, 0.0, 1.0))
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        delta_H_t = self.params.H_bar - self.H_t
        return np.array(
            [
                delta_H_t,
                self.T_t,
            ],
            dtype=np.float32,
        )

    def step(self, action_idx: int):
        if self.user_type is None or self.H_t is None or self.T_t is None:
            raise RuntimeError("Call reset() before step().")

        eta, f = self.action_grid[action_idx]

        delta_H_t = self.params.H_bar - self.H_t

        # RS recommendation
        if delta_H_t > eta:
            u_t = int(self.rng.random() < f)
        else:
            u_t = 0

        # user compliance
        if u_t == 1:
            c_t = int(self.rng.random() < self.T_t)
        else:
            c_t = 0

        # health update
        if c_t == 1:
            delta_H_next = self.params.kappa1 * delta_H_t
        else:
            delta_H_next = self.params.kappa2 * delta_H_t

        delta_H_next = float(np.clip(delta_H_next, 0.0, self.params.H_bar))
        H_next = self.params.H_bar - delta_H_next

        # trust update
        if delta_H_next >= self.user_type.delta_H:
            sign_term = 1.0
        else:
            sign_term = -1.0

        T_next = self.T_t - ((-1) ** u_t) * sign_term * self.user_type.delta_T
        T_next = float(np.clip(T_next, 0.0, 1.0))

        # reward
        loss_t = self.params.lam * delta_H_next + (1.0 - self.params.lam) * self.params.delta_P * c_t
        reward_t = -loss_t

        self.H_t = H_next
        self.T_t = T_next
        self.t += 1
        done = bool(self.t >= self.params.max_steps)

        obs = self._get_obs()
        info = {
            "eta": eta,
            "f": f,
            "u_t": u_t,
            "c_t": c_t,
            "H_t": self.H_t,
            "T_t": self.T_t,
            "delta_H_next": delta_H_next,
            "loss_t": loss_t,
        }
        return obs, reward_t, done, info