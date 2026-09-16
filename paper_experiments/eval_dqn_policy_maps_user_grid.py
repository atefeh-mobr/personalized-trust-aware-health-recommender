from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

from recsim_pt.rs.dqn_health_discrete import DQNHealthDiscrete

from recsim_pt.health.env_health_discrete import (
    HealthTrustDiscreteEnv,
    HealthEnvParams,
    HealthUserType,
)

def eta_to_region(eta: float, delta_H_t: float, k1: float, k2: float) -> int:
    if eta < k1 * delta_H_t:
        return 1
    elif k1 * delta_H_t <= eta < delta_H_t:
        return 2
    elif delta_H_t <= eta < k2 * delta_H_t:
        return 3
    else:
        return 4




def build_checkpoint_name(base_tag: str, delta_T: float, delta_H: float) -> str:
    return f"health_dqn_discrete_{base_tag}_dt_{delta_T:.3f}_dh_{delta_H:.3f}.pt"


def load_trained_dqn(checkpoint_path: str, device: str = "cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    action_grid = ckpt["action_grid"]
    params_dict = ckpt["params"]
    params = HealthEnvParams(**params_dict)

    if "config" in ckpt:
        gamma_rl = ckpt["config"]["gamma_rl"]
        lr = ckpt["config"]["lr"]
        tau = ckpt["config"]["tau"]
        batch_size = ckpt["config"]["batch_size"]
        buffer_capacity = ckpt["config"]["buffer_capacity"]
    else:
        gamma_rl = 0.95
        lr = 1e-3
        tau = 0.01
        batch_size = 128
        buffer_capacity = 100_000

    agent = DQNHealthDiscrete(
        state_dim=2,
        n_actions=len(action_grid),
        lr=lr,
        gamma=gamma_rl,
        tau=tau,
        batch_size=batch_size,
        buffer_capacity=buffer_capacity,
        device=device,
    )
    agent.q_net.load_state_dict(ckpt["q_net_state_dict"])
    agent.q_target.load_state_dict(ckpt["q_net_state_dict"])
    agent.q_net.eval()
    agent.q_target.eval()

    return agent, action_grid, params, ckpt


def evaluate_user_specific_policy_map(
    output_dir,
    base_tag,
    delta_H_vals,
    delta_T_vals,
    DeltaH_t_fixed,
    T_t_fixed,
    device="cpu",
):
    nT = len(delta_T_vals)
    nH = len(delta_H_vals)

    chosen_action_idx_map = np.zeros((nT, nH), dtype=int)
    chosen_eta_map = np.zeros((nT, nH))
    chosen_f_map = np.zeros((nT, nH))
    chosen_region_map = np.zeros((nT, nH), dtype=int)
    chosen_q_map = np.zeros((nT, nH))
    chosen_q_gap_map = np.zeros((nT, nH))
    soft_eta_map = np.zeros((nT, nH))
    soft_f_map = np.zeros((nT, nH))

    missing_ckpts = []

    params_ref = None

    for i, delta_T in enumerate(delta_T_vals):
        for j, delta_H in enumerate(delta_H_vals):
            ckpt_name = build_checkpoint_name(base_tag, float(delta_T), float(delta_H))
            ckpt_path = os.path.join(output_dir, ckpt_name)

            if not os.path.exists(ckpt_path):
                missing_ckpts.append(ckpt_path)
                chosen_action_idx_map[i, j] = -1
                chosen_eta_map[i, j] = np.nan
                chosen_f_map[i, j] = np.nan
                chosen_region_map[i, j] = 0
                chosen_q_map[i, j] = np.nan
                continue

            agent, action_grid, params, ckpt = load_trained_dqn(ckpt_path, device=device)
            params_ref = params

            state = np.array([DeltaH_t_fixed, T_t_fixed], dtype=np.float32)
            s = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)

            with torch.no_grad():
                q_vals = agent.q_net(s).cpu().numpy()[0]
                temp = 0.03
                q_shift = q_vals - np.max(q_vals)
                weights = np.exp(q_shift / temp)
                weights = weights / np.sum(weights)

                etas = np.array([a[0] for a in action_grid], dtype=float)
                freqs = np.array([a[1] for a in action_grid], dtype=float)

                soft_eta = float(np.sum(weights * etas))
                soft_f = float(np.sum(weights * freqs))


            a_idx = int(np.argmax(q_vals))
            eta, f = action_grid[a_idx]

            sorted_q = np.sort(q_vals)
            q_gap = sorted_q[-1] - sorted_q[-2] if len(sorted_q) >= 2 else np.nan
            chosen_q_gap_map[i, j] = q_gap

            region = eta_to_region(
                eta=eta,
                delta_H_t=DeltaH_t_fixed,
                k1=params.kappa1,
                k2=params.kappa2,
            )

            chosen_action_idx_map[i, j] = a_idx
            chosen_eta_map[i, j] = eta
            chosen_f_map[i, j] = f
            chosen_region_map[i, j] = region
            chosen_q_map[i, j] = q_vals[a_idx]
            soft_eta_map[i, j] = soft_eta
            soft_f_map[i, j] = soft_f

    return {
        "action_idx": chosen_action_idx_map,
        "eta": chosen_eta_map,
        "f": chosen_f_map,
        "region": chosen_region_map,
        "q": chosen_q_map,
        "missing_ckpts": missing_ckpts,
        "params_ref": params_ref,
        "q_gap": chosen_q_gap_map,
        "soft_eta": soft_eta_map,
        "soft_f": soft_f_map,
    }





def plot_q_gap_map(delta_H_vals, delta_T_vals, q_gap_map, title="Q-gap map", save_path=None):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    fig = plt.figure(figsize=(5.5, 4.0))
    im = plt.pcolormesh(
        X, Y, q_gap_map,
        shading="auto",
        cmap="viridis",
    )
    plt.xlabel(r"$\delta_H$")
    plt.ylabel(r"$\delta_T$")
    plt.title(title)
    plt.colorbar(im, label="Best Q - Second-best Q")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)




def plot_soft_action_maps(
    delta_H_vals,
    delta_T_vals,
    result_maps,
    DeltaH_t_fixed,
    T_t_fixed,
    title_prefix="User-specific DQN soft summaries",
):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    soft_f_map = result_maps["soft_f"]
    soft_eta_map = result_maps["soft_eta"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)

    im1 = axes[0].pcolormesh(
        X, Y, soft_f_map,
        shading="auto",
        cmap="viridis",
    )
    axes[0].set_title(r"Soft expected $f$", fontsize=11)
    axes[0].set_xlabel(r"$\delta_H$")
    axes[0].set_ylabel(r"$\delta_T$")
    cbar1 = fig.colorbar(im1, ax=axes[0], shrink=0.9, pad=0.02)
    cbar1.set_label(r"$\sum_a w_a f_a$")

    
    im2 = axes[1].pcolormesh(
        X, Y, soft_eta_map,
        shading="auto",
        cmap="magma",
    )
    axes[1].set_title(r"Soft expected $\eta$", fontsize=11)
    axes[1].set_xlabel(r"$\delta_H$")
    axes[1].set_ylabel(r"$\delta_T$")
    cbar2 = fig.colorbar(im2, ax=axes[1], shrink=0.9, pad=0.02)
    cbar2.set_label(r"$\sum_a w_a \eta_a$")

    fig.suptitle(
        rf"{title_prefix}: fixed state $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        fontsize=12
    )

    plt.savefig("foutputs_user_grid/user_specific_soft_action_maps.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_rl_policy_maps(
    delta_H_vals,
    delta_T_vals,
    result_maps,
    DeltaH_t_fixed,
    T_t_fixed,
    title_prefix="User-specific DQN",
):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    f_map = result_maps["f"]
    region_map = result_maps["region"]
    eta_map = result_maps["eta"]

    valid_f = f_map[~np.isnan(f_map)]
    unique_f = sorted(np.unique(valid_f))

    f_to_idx = {f: idx for idx, f in enumerate(unique_f)}
    f_idx_map = np.full_like(f_map, np.nan, dtype=float)

    for f, idx in f_to_idx.items():
        f_idx_map[np.isclose(f_map, f)] = idx

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.8), constrained_layout=True)

    cmap_f = plt.get_cmap("viridis", len(unique_f))
    im1 = axes[0].pcolormesh(
        X, Y, f_idx_map,
        cmap=cmap_f,
        vmin=-0.5,
        vmax=len(unique_f) - 0.5,
        shading="auto"
    )
    axes[0].set_title(r"RL-selected $f$", fontsize=11)
    axes[0].set_xlabel(r"$\delta_H$")
    axes[0].set_ylabel(r"$\delta_T$")
    cbar1 = fig.colorbar(im1, ax=axes[0], shrink=0.9, pad=0.02, ticks=np.arange(len(unique_f)))
    cbar1.set_ticklabels([f"{f:.2f}" for f in unique_f])

    cmap_regions = ListedColormap([
        "#2C7FB8",  
        "#7FCDBB",  
        "#F8766D",  
        "#B2182B",  
    ])


    im3 = axes[1].pcolormesh(
        X, Y, eta_map,
        shading="auto",
        cmap="magma",
    )
    axes[1].set_title(r"RL-selected $\eta$", fontsize=11)
    axes[1].set_xlabel(r"$\delta_H$")
    axes[1].set_ylabel(r"$\delta_T$")
    cbar3 = fig.colorbar(im3, ax=axes[1], shrink=0.9, pad=0.02)
    cbar3.set_label(r"$\eta$")

    
    fig.suptitle(
        rf"{title_prefix}: fixed state $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        fontsize=12
    )

    plt.savefig("foutputs_user_grid/user_specific_policy_map.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)



def evaluate_one_user(
    output_dir,
    base_tag,
    delta_T,
    delta_H,
    DeltaH_t_fixed,
    T_t_fixed,
    device="cpu",
):
    ckpt_name = build_checkpoint_name(base_tag, float(delta_T), float(delta_H))
    ckpt_path = os.path.join(output_dir, ckpt_name)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    agent, action_grid, params, ckpt = load_trained_dqn(ckpt_path, device=device)

    state = np.array([DeltaH_t_fixed, T_t_fixed], dtype=np.float32)
    s = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)

    with torch.no_grad():
        q_vals = agent.q_net(s).cpu().numpy()[0]

    a_idx = int(np.argmax(q_vals))
    eta, f = action_grid[a_idx]

    region = eta_to_region(
        eta=eta,
        delta_H_t=DeltaH_t_fixed,
        k1=params.kappa1,
        k2=params.kappa2,
    )

    return {
        "delta_T": delta_T,
        "delta_H": delta_H,
        "state": {
            "T_t": T_t_fixed,
            "DeltaH_t": DeltaH_t_fixed,
        },
        "action_idx": a_idx,
        "eta": eta,
        "f": f,
        "region": region,
        "q_vals": q_vals,
        "best_q": q_vals[a_idx],
        "checkpoint_path": ckpt_path,
    }

def rollout_one_user_specific_rl(
    output_dir,
    base_tag,
    delta_T,
    delta_H,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0=1.0,
    K=30,
    gamma_eval=0.95,
    seed=0,
    device="cpu",
):
    ckpt_name = build_checkpoint_name(base_tag, float(delta_T), float(delta_H))
    ckpt_path = os.path.join(output_dir, ckpt_name)

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    agent, action_grid, params, ckpt = load_trained_dqn(ckpt_path, device=device)

    env = HealthTrustDiscreteEnv(params=params, action_grid=action_grid, seed=seed)
    user_type = HealthUserType(delta_T=float(delta_T), delta_H=float(delta_H))

    H_init = H_0 - DeltaH_t_fixed
    state = env.reset(H0=H_init, T0=T_t_fixed, user_type=user_type)

    total_reward = 0.0
    disc = 1.0

    for _ in range(K):
        s = torch.tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)

        with torch.no_grad():
            q_vals = agent.q_net(s).cpu().numpy()[0]

        action_idx = int(np.argmax(q_vals))

        next_state, reward, done, info = env.step(action_idx)

        total_reward += disc * reward
        disc *= gamma_eval
        state = next_state

        if done:
            break

    return total_reward


def evaluate_user_specific_rl_reward_map(
    output_dir,
    base_tag,
    delta_H_vals,
    delta_T_vals,
    T_t_fixed,
    DeltaH_t_fixed,
    H_0=1.0,
    K=30,
    N_MC=20,
    gamma_eval=0.95,
    device="cpu",
):
    nT = len(delta_T_vals)
    nH = len(delta_H_vals)

    reward_map = np.full((nT, nH), np.nan, dtype=float)
    reward_std_map = np.full((nT, nH), np.nan, dtype=float)

    missing_ckpts = []

    for i, delta_T in enumerate(delta_T_vals):
        print(f"[reward] row {i+1}/{len(delta_T_vals)}: delta_T={delta_T:.3f}")
        for j, delta_H in enumerate(delta_H_vals):
            ckpt_name = build_checkpoint_name(base_tag, float(delta_T), float(delta_H))
            ckpt_path = os.path.join(output_dir, ckpt_name)

            if not os.path.exists(ckpt_path):
                missing_ckpts.append(ckpt_path)
                continue

            rewards = []
            for mc in range(N_MC):
                total_reward = rollout_one_user_specific_rl(
                    output_dir=output_dir,
                    base_tag=base_tag,
                    delta_T=float(delta_T),
                    delta_H=float(delta_H),
                    T_t_fixed=T_t_fixed,
                    DeltaH_t_fixed=DeltaH_t_fixed,
                    H_0=H_0,
                    K=K,
                    gamma_eval=gamma_eval,
                    seed=mc,
                    device=device,
                )
                rewards.append(total_reward)

            reward_map[i, j] = float(np.mean(rewards))
            reward_std_map[i, j] = float(np.std(rewards))

    return {
        "reward_mean": reward_map,
        "reward_std": reward_std_map,
        "missing_ckpts": missing_ckpts,
    }



def plot_reward_map(delta_H_vals, delta_T_vals, reward_map, title="Reward map", save_path=None):
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    fig = plt.figure(figsize=(5.5, 4.0))
    im = plt.pcolormesh(
        X, Y, reward_map,
        shading="auto",
        cmap="viridis",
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



if __name__ == "__main__":
    output_dir = "foutputs_user_grid"
    base_tag = "fdisc_usergrid"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    delta_T_vals = np.linspace(0.0, 1.0, 11)
    delta_H_vals = np.linspace(0.0, 1.0, 11)

    T_t_fixed = 0.5
    DeltaH_t_fixed = 0.2

    maps = evaluate_user_specific_policy_map(
        output_dir=output_dir,
        base_tag=base_tag,
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        DeltaH_t_fixed=DeltaH_t_fixed,
        T_t_fixed=T_t_fixed,
        device=device,
    )

    if len(maps["missing_ckpts"]) > 0:
        print("Missing checkpoints:")
        for p in maps["missing_ckpts"][:10]:
            print("  ", p)
        print(f"... total missing: {len(maps['missing_ckpts'])}")

    plot_rl_policy_maps(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        result_maps=maps,
        DeltaH_t_fixed=DeltaH_t_fixed,
        T_t_fixed=T_t_fixed,
        title_prefix="User-specific DQN",
    )

    np.save("foutputs_user_grid/user_specific_rl_f_map.npy", maps["f"])
    np.save("foutputs_user_grid/user_specific_rl_region_map.npy", maps["region"])
    np.save("foutputs_user_grid/user_specific_rl_eta_map.npy", maps["eta"])
    np.save("foutputs_user_grid/user_specific_rl_q_map.npy", maps["q"])


    plot_soft_action_maps(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        result_maps=maps,
        DeltaH_t_fixed=DeltaH_t_fixed,
        T_t_fixed=T_t_fixed,
        title_prefix="User-specific DQN soft summaries",
    )

    np.save("foutputs_user_grid/user_specific_rl_soft_eta_map.npy", maps["soft_eta"])
    np.save("foutputs_user_grid/user_specific_rl_soft_f_map.npy", maps["soft_f"])


    # -------------------------------------------------
    # 2) Reward map
    # -------------------------------------------------
    reward_results = evaluate_user_specific_rl_reward_map(
        output_dir=output_dir,
        base_tag=base_tag,
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        T_t_fixed=T_t_fixed,
        DeltaH_t_fixed=DeltaH_t_fixed,
        H_0=1.0,
        K=30,
        N_MC=20,
        gamma_eval=0.95,
        device=device,
    )

    if len(reward_results["missing_ckpts"]) > 0:
        print("Missing checkpoints for reward map:")
        for p in reward_results["missing_ckpts"][:10]:
            print("  ", p)
        print(f"... total missing: {len(reward_results['missing_ckpts'])}")

    plot_reward_map(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        reward_map=reward_results["reward_mean"],
        title=rf"User-specific RL 30-step reward, fixed $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        save_path="foutputs_user_grid/user_specific_rl_reward_map.png",
    )


    plot_q_gap_map(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        q_gap_map=maps["q_gap"],
        title=rf"User-specific RL Q-gap, fixed $(T_t,\Delta H_t)=({T_t_fixed:.2f},{DeltaH_t_fixed:.2f})$",
        save_path="foutputs_user_grid/user_specific_rl_q_gap_map.png",
    )

    np.save("foutputs_user_grid/user_specific_rl_reward_mean.npy", reward_results["reward_mean"])
    np.save("foutputs_user_grid/user_specific_rl_reward_std.npy", reward_results["reward_std"])

    print("Saved policy and reward outputs to foutputs_user_grid/")
