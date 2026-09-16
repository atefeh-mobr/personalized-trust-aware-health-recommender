from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm


from recsim_pt.health.env_health_discrete import (
    HealthTrustDiscreteEnv,
    HealthEnvParams,
    HealthUserType,
)


# =========================================================
# 1) Analytical expected two-step value by eta-region
#    Region convention (matches paper):
#      R1: eta < k1 * DeltaH_t
#      R2: k1 * DeltaH_t <= eta < DeltaH_t
#      R3: DeltaH_t <= eta < k2 * DeltaH_t
#      R4: eta >= k2 * DeltaH_t
# =========================================================
def evaluate_expected_value(delta_H, delta_T, f, H_0, H_t, T_t, k1, k2, gamma, lam, delta_P):
    dH = H_0 - H_t

    T_plus = np.clip(T_t + delta_T, 0, 1)
    T_minus = np.clip(T_t - delta_T, 0, 1)

    # We use:
    #   lam      = weight on health loss
    #   1-lam    = weight on productivity term
    #   delta_P  = productivity loss when complying

    # -------------------------
    # Region 4: eta >= k2*dH
    # -------------------------
    E4 = lam * (1 + gamma * k2) * k2 * dH

    # -------------------------
    # Region 3: dH <= eta < k2*dH
    # -------------------------
    if dH < delta_H / k2:
        E3 = lam * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH \
             + (1 - lam) * (gamma * f * T_plus * delta_P)
    else:
        E3 = lam * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH \
             + (1 - lam) * (gamma * f * T_minus * delta_P)

    # -------------------------
    # Region 2: k1*dH <= eta < dH
    # -------------------------
    if dH < delta_H / k2:
        E2 = lam * (
                (1 - f) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
                + f * (1 - T_t) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
                + f * T_t * k1 * (1 + gamma * k2) * dH
             ) \
             + (1 - lam) * (
                f * T_t + gamma * (f * (1 - f) * T_plus + f * f * (1 - T_t) * T_minus)
             ) * delta_P
    else:
        E2 = lam * (
                (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
                + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
                + f * T_t * (1 + gamma * k2) * k1 * dH
             ) \
             + (1 - lam) * (
                f * T_t + gamma * (f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus)
             ) * delta_P

    # -------------------------
    # Region 1: eta < k1*dH
    # -------------------------
    if dH < delta_H / k2:
        E1 = lam * (
                (1 - f) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
                + f * (1 - T_t) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
                + f * T_t * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k1 * dH
             ) \
             + (1 - lam) * (
                f * T_t + gamma * (
                    f * (1 - f) * T_plus + f * f * (1 - T_t) * T_minus + f * f * T_t * T_minus
                )
             ) * delta_P

    elif delta_H / k2 <= dH < delta_H / k1:
        E1 = lam * (
                (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
                + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
                + f * T_t * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k1 * dH
             ) \
             + (1 - lam) * (
                f * T_t + gamma * (
                    f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus + f * f * T_t * T_minus
                )
             ) * delta_P
    else:
        E1 = lam * (
                (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
                + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
                + f * T_t * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k1 * dH
             ) \
             + (1 - lam) * (
                f * T_t + gamma * (
                    f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus + f * f * T_t * T_plus
                )
             ) * delta_P

    expected_values = np.array([E1, E2, E3, E4], dtype=float)

    min_val = np.min(expected_values)
    optimal_idx = np.where(expected_values == min_val)[0][-1]
    return expected_values, int(optimal_idx) + 1, float(expected_values[optimal_idx])
    
    

# =========================================================
# 2) Common action grid (must match RL training)
# =========================================================
def build_action_grid():
    eta_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
    f_grid = [0, 0.25, 0.50, 0.75, 1]
    return list(itertools.product(eta_grid, f_grid))


ACTION_GRID = build_action_grid()
ETA_GRID = sorted(set(a[0] for a in ACTION_GRID))
F_GRID = sorted(set(a[1] for a in ACTION_GRID))


# =========================================================
# 3) Region helpers
# =========================================================
def eta_to_region(eta: float, delta_H_t: float, k1: float, k2: float) -> int:
    if eta < k1 * delta_H_t:
        return 1
    elif k1 * delta_H_t <= eta < delta_H_t:
        return 2
    elif delta_H_t <= eta < k2 * delta_H_t:
        return 3
    else:
        return 4


def choose_eta_from_region(region: int, delta_H_t: float, eta_grid, k1: float, k2: float) -> float:
    eta_grid = np.array(sorted(eta_grid), dtype=float)

    if region == 1:
        feasible = eta_grid[eta_grid < k1 * delta_H_t]
        return float(feasible[-1] if len(feasible) > 0 else eta_grid[0])

    elif region == 2:
        feasible = eta_grid[(eta_grid >= k1 * delta_H_t) & (eta_grid < delta_H_t)]
        if len(feasible) > 0:
            center = 0.5 * (k1 * delta_H_t + delta_H_t)
            return float(feasible[np.argmin(np.abs(feasible - center))])
        fallback = eta_grid[eta_grid < delta_H_t]
        return float(fallback[-1] if len(fallback) > 0 else eta_grid[0])

    elif region == 3:
        feasible = eta_grid[(eta_grid >= delta_H_t) & (eta_grid < k2 * delta_H_t)]
        if len(feasible) > 0:
            center = 0.5 * (delta_H_t + k2 * delta_H_t)
            return float(feasible[np.argmin(np.abs(feasible - center))])
        fallback = eta_grid[eta_grid >= delta_H_t]
        return float(fallback[0] if len(fallback) > 0 else eta_grid[-1])

    else:  # region == 4
        feasible = eta_grid[eta_grid >= k2 * delta_H_t]
        return float(feasible[0] if len(feasible) > 0 else eta_grid[-1])


def action_to_index(eta: float, f: float, action_grid):
    for idx, (eta_i, f_i) in enumerate(action_grid):
        if np.isclose(eta, eta_i) and np.isclose(f, f_i):
            return idx
    raise ValueError(f"Action (eta={eta}, f={f}) not found in action grid.")


# =========================================================
# 4) Analytical policy at the INITIAL state
#   (Figure 1 policy heatmaps)
# =========================================================
def choose_analytic_action(
    delta_H_user,
    delta_T_user,
    DeltaH_t,
    T_t,
    H_0,
    k1,
    k2,
    gamma,
    lam,
    delta_P,
    eta_grid,
    f_grid,
    action_grid,
):
    best_val = np.inf
    best_f = None
    best_region = None

    H_t = H_0 - DeltaH_t

    for f in f_grid:
        _, region, val = evaluate_expected_value(
            delta_H=delta_H_user,
            delta_T=delta_T_user,
            f=f,
            H_0=H_0,
            H_t=H_t,
            T_t=T_t,
            k1=k1,
            k2=k2,
            gamma=gamma,
            lam=lam,
            delta_P=delta_P,
        )
        if val < best_val:
            best_val = val
            best_f = float(f)
            best_region = int(region)

    chosen_eta = choose_eta_from_region(
        region=best_region,
        delta_H_t=DeltaH_t,
        eta_grid=eta_grid,
        k1=k1,
        k2=k2,
    )
    action_idx = action_to_index(chosen_eta, best_f, action_grid)

    return {
        "action_idx": action_idx,
        "eta": chosen_eta,
        "f": best_f,
        "region": best_region,
        "value": best_val,
    }


def evaluate_analytic_policy_maps(
    delta_H_vals,
    delta_T_vals,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0,
    k1,
    k2,
    gamma,
    lam,
    delta_P,
    eta_grid,
    f_grid,
    action_grid,
):
    nT = len(delta_T_vals)
    nH = len(delta_H_vals)

    f_map = np.zeros((nT, nH))
    region_map = np.zeros((nT, nH), dtype=int)
    eta_map = np.zeros((nT, nH))
    value_map = np.zeros((nT, nH))

    for i, delta_T in enumerate(delta_T_vals):
        print(f"[policy] row {i+1}/{len(delta_T_vals)}: delta_T={delta_T:.3f}")
        for j, delta_H in enumerate(delta_H_vals):
            choice = choose_analytic_action(
                delta_H_user=float(delta_H),
                delta_T_user=float(delta_T),
                DeltaH_t=DeltaH_t_fixed,
                T_t=T_t_fixed,
                H_0=H_0,
                k1=k1,
                k2=k2,
                gamma=gamma,
                lam=lam,
                delta_P=delta_P,
                eta_grid=eta_grid,
                f_grid=f_grid,
                action_grid=action_grid,
            )
            f_map[i, j] = choice["f"]
            region_map[i, j] = choice["region"]
            eta_map[i, j] = choice["eta"]
            value_map[i, j] = choice["value"]

    return {"f": f_map, "region": region_map, "eta": eta_map, "value": value_map}


# =========================================================
# 5) Rollout-based reward map for the analytical policy
# =========================================================
def rollout_analytic_policy(
    env_params,
    action_grid,
    user_type,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0=1.0,
    gamma_a=0.95,
    lam_a=0.5,
    delta_P_a=0.2,
    K=30,
    gamma_eval=1.0,
    seed=0,
):
    env = HealthTrustDiscreteEnv(params=env_params, action_grid=action_grid, seed=seed)
    H_init = H_0 - DeltaH_t_fixed
    state = env.reset(H0=H_init, T0=T_t_fixed, user_type=user_type)

    total_reward = 0.0
    disc = 1.0

    for _ in range(K):
        DeltaH_t = float(state[0])
        T_t = float(state[1])

        choice = choose_analytic_action(
            delta_H_user=float(user_type.delta_H),
            delta_T_user=float(user_type.delta_T),
            DeltaH_t=DeltaH_t,
            T_t=T_t,
            H_0=H_0,
            k1=env_params.kappa1,
            k2=env_params.kappa2,
            gamma=gamma_a,
            lam=lam_a,
            delta_P=delta_P_a,
            eta_grid=ETA_GRID,
            f_grid=F_GRID,
            action_grid=action_grid,
        )

        next_state, reward, done, info = env.step(choice["action_idx"])
        total_reward += disc * reward
        disc *= gamma_eval
        state = next_state

        if done:
            break

    return total_reward


def rollout_analytic_policy_receding_horizon(
    env_params,
    action_grid,
    user_type,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0=1.0,
    gamma_a=0.95,
    lam_a=0.5,
    delta_P_a=0.2,
    K=30,
    gamma_eval=0.95,
    seed=0,
):
    env = HealthTrustDiscreteEnv(params=env_params, action_grid=action_grid, seed=seed)

    H_init = H_0 - DeltaH_t_fixed
    state = env.reset(H0=H_init, T0=T_t_fixed, user_type=user_type)

    total_reward = 0.0
    disc = 1.0
    t = 0

    while t < K:
      DeltaH_t = float(state[0])
      T_t = float(state[1])

      choice = choose_analytic_action(
          delta_H_user=float(user_type.delta_H),
          delta_T_user=float(user_type.delta_T),
          DeltaH_t=DeltaH_t,
          T_t=T_t,
          H_0=H_0,
          k1=env_params.kappa1,
          k2=env_params.kappa2,
          gamma=gamma_a,
          lam=lam_a,
          delta_P=delta_P_a,
          eta_grid=ETA_GRID,
          f_grid=F_GRID,
          action_grid=action_grid,
      )

      action_idx = choice["action_idx"]

      for _ in range(1):
          if t >= K:
              break

          next_state, reward, done, info = env.step(action_idx)

          total_reward += disc * reward
          disc *= gamma_eval

          state = next_state
          t += 1

          if done:
              return total_reward

    return total_reward

def evaluate_analytic_reward_map(
    env_params,
    action_grid,
    delta_H_vals,
    delta_T_vals,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0=1.0,
    gamma_a=0.95,
    lam_a=0.5,
    delta_P_a=0.2,
    K=30,
    N_MC=20,
    gamma_eval=1.0,
):
    nT = len(delta_T_vals)
    nH = len(delta_H_vals)
    reward_map = np.zeros((nT, nH))

    for i, delta_T in enumerate(delta_T_vals):
        print(f"[reward] row {i+1}/{len(delta_T_vals)}: delta_T={delta_T:.3f}")
        for j, delta_H in enumerate(delta_H_vals):
            user_type = HealthUserType(delta_T=float(delta_T), delta_H=float(delta_H))
            rewards = []

            for mc in range(N_MC):
                total_reward = rollout_analytic_policy_receding_horizon(
                    env_params=env_params,
                    action_grid=action_grid,
                    user_type=user_type,
                    T_t_fixed=T_t_fixed,
                    DeltaH_t_fixed=DeltaH_t_fixed,
                    H_0=H_0,
                    gamma_a=gamma_a,
                    lam_a=lam_a,
                    delta_P_a=delta_P_a,
                    K=K,
                    gamma_eval=gamma_eval,
                    seed=mc,
                )
                rewards.append(total_reward)

            reward_map[i, j] = float(np.mean(rewards))

    return reward_map


# =========================================================
# 6) Plotting
# =========================================================
def plot_policy_maps(delta_H_vals, delta_T_vals, maps, k1, k2, DeltaH_t_fixed, title_prefix="Analytical", save_path=None):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    f_map = maps["f"]
    region_map = maps["region"]



    def f_to_fixed_index(f):
        if np.isclose(f, 0.00):
            return 1
        elif np.isclose(f, 0.25):
            return 2
        elif np.isclose(f, 0.50):
            return 3
        elif np.isclose(f, 0.75):
            return 4
        elif np.isclose(f, 1.00):
            return 5
        else:
            raise ValueError(f"Unexpected frequency value {f}")

    cmap_f = ListedColormap([
        "#440154",
        "#3b528b",
        "#21918c",
        "#5ec962",
        "#fde725",
    ])
    norm_f = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap_f.N)

    f_idx_map = np.vectorize(f_to_fixed_index)(f_map)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)

    im1 = axes[0].pcolormesh(
        X, Y, f_idx_map,
        cmap=cmap_f,
        norm=norm_f,
        shading="auto",
    )
    axes[0].set_title(r"Short-horizon Selected $f$", fontsize=11)
    axes[0].set_xlabel(r"$\delta_H$")
    axes[0].set_ylabel(r"$\delta_T$")

    cbar1 = fig.colorbar(im1, ax=axes[0], shrink=0.9, pad=0.02, ticks=[1, 2, 3, 4, 5])
    cbar1.set_ticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])

    cmap_eta = plt.get_cmap("magma")
    vmin, vmax = 0.10, 0.90

    def sample_color(x):
        x = np.clip(x, vmin, vmax)
        z = (x - vmin) / (vmax - vmin)
        return cmap_eta(z)

    b1 = k1 * DeltaH_t_fixed
    b2 = DeltaH_t_fixed
    b3 = k2 * DeltaH_t_fixed

    cmap_regions = ListedColormap([
        sample_color(b1),    # R1
        sample_color(b2),    # R2
        sample_color(b3),    # R3
        sample_color(vmax),  # R4
    ])


    norm_regions = BoundaryNorm([0.5, 1.5, 2.5, 3.5, 4.5], cmap_regions.N)

    im2 = axes[1].pcolormesh(
        X, Y, region_map,
        cmap=cmap_regions,
        norm=norm_regions,
        shading="auto",
    )
    axes[1].set_title(r"Short-horizon Selected $\eta$-region", fontsize=11)
    axes[1].set_xlabel(r"$\delta_H$")
    axes[1].set_ylabel(r"$\delta_T$")
    cbar2 = fig.colorbar(im2, ax=axes[1], shrink=0.9, pad=0.02, ticks=[1, 2, 3, 4])
    cbar2.set_ticklabels(["R1", "R2", "R3", "R4"])

    fig.suptitle(title_prefix, fontsize=12)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)



def plot_reward_map(delta_H_vals, delta_T_vals, reward_map, title="Reward map", save_path=None, vmin=None, vmax=None):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    fig = plt.figure(figsize=(5.5, 4.0))
    im = plt.pcolormesh(
        X, Y, reward_map,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    plt.xlabel(r"$\delta_H$")
    plt.ylabel(r"$\delta_T$")
    plt.title(title)
    plt.colorbar(im, label="Average 30-step reward")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# =========================================================
# 7) Main
# =========================================================
def main():
    H_0 = 1.0
    T_t_fixed = 0.5
    DeltaH_t_fixed = 0.2

    os.makedirs("outputs", exist_ok=True)

    # User-type grid used in the paper experiments
    delta_T_vals = np.linspace(0.0, 1, 11)
    delta_H_vals = np.linspace(0.0, H_0, 11)

    env_params = HealthEnvParams(
        H_bar=1.0,
        kappa1=0.7,
        kappa2=1.2,
        lam=0.5,
        delta_P=0.2,
        gamma=0.95,
        horizon_lookahead=30,
        max_steps=30,
    )

    # -------- Policy heatmaps (NO rollouts needed) --------
    analytic_policy_maps = evaluate_analytic_policy_maps(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        T_t_fixed=T_t_fixed,
        DeltaH_t_fixed=DeltaH_t_fixed,
        H_0=H_0,
        k1=env_params.kappa1,
        k2=env_params.kappa2,
        gamma=env_params.gamma,
        lam=env_params.lam,
        delta_P=env_params.delta_P,
        eta_grid=ETA_GRID,
        f_grid=F_GRID,
        action_grid=ACTION_GRID,
    )

    plot_policy_maps(
        delta_H_vals,
        delta_T_vals,
        analytic_policy_maps,
        k1=env_params.kappa1,
        k2=env_params.kappa2,
        DeltaH_t_fixed=DeltaH_t_fixed,
        title_prefix=rf"Analytical policy, fixed $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        save_path="outputs/analytic_policy_maps.png",
    )

    # -------- Reward heatmap (rollout average) --------
    analytic_reward_map = evaluate_analytic_reward_map(
        env_params=env_params,
        action_grid=ACTION_GRID,
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        T_t_fixed=T_t_fixed,
        DeltaH_t_fixed=DeltaH_t_fixed,
        H_0=H_0,
        gamma_a=env_params.gamma,
        lam_a=env_params.lam,
        delta_P_a=env_params.delta_P,
        K=30,
        N_MC=20,
        gamma_eval=0.95,
    )

    plot_reward_map(
        delta_H_vals,
        delta_T_vals,
        analytic_reward_map,
        title=rf"Analytical 30-step reward, fixed $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        save_path="outputs/analytic_reward_map.png",
    )


    np.save("outputs/analytic_f_map.npy", analytic_policy_maps["f"])
    np.save("outputs/analytic_region_map.npy", analytic_policy_maps["region"])
    np.save("outputs/analytic_eta_map.npy", analytic_policy_maps["eta"])
    np.save("outputs/analytic_value_map.npy", analytic_policy_maps["value"])
    np.save("outputs/analytic_reward_map.npy", analytic_reward_map)
    np.save("outputs/delta_H_vals.npy", delta_H_vals)
    np.save("outputs/delta_T_vals.npy", delta_T_vals)

    print("Saved analytical outputs to outputs/")


if __name__ == "__main__":
    main()