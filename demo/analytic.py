from __future__ import annotations

import numpy as np


def evaluate_expected_value(delta_H, delta_T, f, H_0, H_t, T_t, k1, k2, gamma, lam, delta_P):
    """Two-step analytical objective for the four eta regions in Proposition 1.

    Returns E1..E4, the minimizing region (1..4), and its objective value.
    Ties follow the current experiment convention: choose the highest-index region.
    """
    dH = H_0 - H_t
    T_plus = np.clip(T_t + delta_T, 0, 1)
    T_minus = np.clip(T_t - delta_T, 0, 1)

    E4 = lam * (1 + gamma * k2) * k2 * dH

    if dH < delta_H / k2:
        E3 = lam * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH \
             + (1 - lam) * (gamma * f * T_plus * delta_P)
    else:
        E3 = lam * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH \
             + (1 - lam) * (gamma * f * T_minus * delta_P)

    if dH < delta_H / k2:
        E2 = lam * (
            (1 - f) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
            + f * (1 - T_t) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
            + f * T_t * k1 * (1 + gamma * k2) * dH
        ) + (1 - lam) * (
            f * T_t + gamma * (f * (1 - f) * T_plus + f * f * (1 - T_t) * T_minus)
        ) * delta_P
    else:
        E2 = lam * (
            (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
            + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
            + f * T_t * (1 + gamma * k2) * k1 * dH
        ) + (1 - lam) * (
            f * T_t + gamma * (f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus)
        ) * delta_P

    if dH < delta_H / k2:
        E1 = lam * (
            (1 - f) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
            + f * (1 - T_t) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
            + f * T_t * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k1 * dH
        ) + (1 - lam) * (
            f * T_t + gamma * (
                f * (1 - f) * T_plus + f * f * (1 - T_t) * T_minus + f * f * T_t * T_minus
            )
        ) * delta_P
    elif delta_H / k2 <= dH < delta_H / k1:
        E1 = lam * (
            (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
            + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
            + f * T_t * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k1 * dH
        ) + (1 - lam) * (
            f * T_t + gamma * (
                f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus + f * f * T_t * T_minus
            )
        ) * delta_P
    else:
        E1 = lam * (
            (1 - f) * (1 + gamma * (k2 + f * T_minus * (k1 - k2))) * k2 * dH
            + f * (1 - T_t) * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k2 * dH
            + f * T_t * (1 + gamma * (k2 + f * T_plus * (k1 - k2))) * k1 * dH
        ) + (1 - lam) * (
            f * T_t + gamma * (
                f * (1 - f) * T_minus + f * f * (1 - T_t) * T_plus + f * f * T_t * T_plus
            )
        ) * delta_P

    expected_values = np.array([E1, E2, E3, E4], dtype=float)
    min_val = np.min(expected_values)
    optimal_idx = np.where(expected_values == min_val)[0][-1]
    return expected_values, int(optimal_idx) + 1, float(expected_values[optimal_idx])


def eta_to_region(eta: float, delta_H_t: float, k1: float, k2: float) -> int:
    if eta < k1 * delta_H_t:
        return 1
    if eta < delta_H_t:
        return 2
    if eta < k2 * delta_H_t:
        return 3
    return 4


def choose_eta_from_region(region: int, delta_H_t: float, eta_grid, k1: float, k2: float) -> float:
    eta_grid = np.array(sorted(float(x) for x in eta_grid), dtype=float)
    if region == 1:
        feasible = eta_grid[eta_grid < k1 * delta_H_t]
        return float(feasible[-1] if len(feasible) else eta_grid[0])
    if region == 2:
        feasible = eta_grid[(eta_grid >= k1 * delta_H_t) & (eta_grid < delta_H_t)]
        if len(feasible):
            center = 0.5 * (k1 * delta_H_t + delta_H_t)
            return float(feasible[np.argmin(np.abs(feasible - center))])
        fallback = eta_grid[eta_grid < delta_H_t]
        return float(fallback[-1] if len(fallback) else eta_grid[0])
    if region == 3:
        feasible = eta_grid[(eta_grid >= delta_H_t) & (eta_grid < k2 * delta_H_t)]
        if len(feasible):
            center = 0.5 * (delta_H_t + k2 * delta_H_t)
            return float(feasible[np.argmin(np.abs(feasible - center))])
        fallback = eta_grid[eta_grid >= delta_H_t]
        return float(fallback[0] if len(fallback) else eta_grid[-1])
    feasible = eta_grid[eta_grid >= k2 * delta_H_t]
    return float(feasible[0] if len(feasible) else eta_grid[-1])


def choose_analytic_action(*, delta_H_user, delta_T_user, DeltaH_t, T_t, H_0, k1, k2, gamma, lam, delta_P, eta_grid, f_grid):
    best = None
    H_t = H_0 - DeltaH_t
    rows = []
    for f in sorted(float(x) for x in f_grid):
        values, region, value = evaluate_expected_value(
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
        eta = choose_eta_from_region(region, DeltaH_t, eta_grid, k1, k2)
        row = {"f": f, "region": region, "eta": eta, "value": value, "E": values}
        rows.append(row)
        if best is None or value < best["value"]:
            best = row
    return best, rows


def analytic_user_type_map(*, delta_H_vals, delta_T_vals, DeltaH_t, T_t, H_0, k1, k2, gamma, lam, delta_P, eta_grid, f_grid):
    shape = (len(delta_T_vals), len(delta_H_vals))
    f_map = np.zeros(shape)
    eta_map = np.zeros(shape)
    region_map = np.zeros(shape, dtype=int)
    value_map = np.zeros(shape)
    for i, delta_T in enumerate(delta_T_vals):
        for j, delta_H in enumerate(delta_H_vals):
            best, _ = choose_analytic_action(
                delta_H_user=float(delta_H), delta_T_user=float(delta_T),
                DeltaH_t=DeltaH_t, T_t=T_t, H_0=H_0,
                k1=k1, k2=k2, gamma=gamma, lam=lam, delta_P=delta_P,
                eta_grid=eta_grid, f_grid=f_grid,
            )
            f_map[i, j] = best["f"]
            eta_map[i, j] = best["eta"]
            region_map[i, j] = best["region"]
            value_map[i, j] = best["value"]
    return {"f": f_map, "eta": eta_map, "region": region_map, "value": value_map}
