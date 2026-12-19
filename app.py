import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from matplotlib.colors import ListedColormap, BoundaryNorm
from demo.analytic import choose_analytic_action, analytic_user_type_map, eta_to_region
from demo.presets import PRESETS
from demo.training import train_single_user, greedy_action
from recsim_pt.health.env_health_discrete import HealthEnvParams, HealthUserType

from pathlib import Path

from paper_experiments.eval_dqn_policy_maps_user_grid import (
    evaluate_user_specific_policy_map,
)



st.set_page_config(page_title="Trust-Aware Health Recommender", layout="wide")
st.title("Trust-Aware Health Recommender")
st.caption(
    "Interactive demo of the short-horizon analytical policy and a user-specific DQN. "
    "The paper experiment scripts are kept separately under `paper_experiments/`."
)

preset_name = st.sidebar.selectbox("Preset", list(PRESETS))
preset = PRESETS[preset_name]

st.sidebar.header("Model parameters")
H_bar = st.sidebar.number_input("H̄", 0.1, 10.0, float(preset["H_bar"]), 0.1)
kappa1 = st.sidebar.number_input("κ₁", 0.01, 0.99, float(preset["kappa1"]), 0.05)
kappa2 = st.sidebar.number_input("κ₂", 1.01, 5.0, float(preset["kappa2"]), 0.05)
lam = st.sidebar.slider("λ", 0.0, 1.0, float(preset["lam"]), 0.05)
delta_P = st.sidebar.slider("δ_P", 0.0, 1.0, float(preset["delta_P"]), 0.05)
gamma = st.sidebar.slider("γ", 0.0, 1.0, float(preset["gamma"]), 0.05)
max_steps = st.sidebar.number_input("RL episode horizon", 2, 100, int(preset["max_steps"]), 1)

st.sidebar.header("Current state and user type")
DeltaH_t = st.sidebar.slider(
    "ΔH_t", 0.0, float(H_bar), min(float(preset["DeltaH_t"]), float(H_bar)), 0.01
)
T_t = st.sidebar.slider("T_t", 0.0, 1.0, float(preset["T_t"]), 0.01)
delta_H_user = st.sidebar.slider(
    "δ_H (user health threshold)",
    0.0,
    float(H_bar),
    min(float(preset["delta_H_user"]), float(H_bar)),
    0.01,
)
delta_T_user = st.sidebar.slider(
    "δ_T (trust step)", 0.0, 1.0, float(preset["delta_T_user"]), 0.01
)

eta_grid = preset["eta_grid"]
f_grid = preset["f_grid"]
params = HealthEnvParams(
    H_bar=H_bar,
    kappa1=kappa1,
    kappa2=kappa2,
    lam=lam,
    delta_P=delta_P,
    gamma=gamma,
    max_steps=max_steps,
)
user_type = HealthUserType(delta_T=delta_T_user, delta_H=delta_H_user)

current_signature = (
    preset_name, H_bar, kappa1, kappa2, lam, delta_P, gamma, max_steps,
    delta_H_user, delta_T_user, tuple(eta_grid), tuple(f_grid),
)

# analytical_tab, rl_tab, maps_tab = st.tabs([
#     "Analytical policy", "Train RL demo", "Analytical map"
# ])

analytical_tab, rl_tab, maps_tab, rl_maps_tab = st.tabs([
    "Analytical policy",
    "Train RL demo",
    "Analytical map",
    "RL policy map"
])

with analytical_tab:
    best, rows = choose_analytic_action(
        delta_H_user=delta_H_user,
        delta_T_user=delta_T_user,
        DeltaH_t=DeltaH_t,
        T_t=T_t,
        H_0=H_bar,
        k1=kappa1,
        k2=kappa2,
        gamma=gamma,
        lam=lam,
        delta_P=delta_P,
        eta_grid=eta_grid,
        f_grid=f_grid,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Optimal region", f"R{best['region']}")
    c2.metric("Representative η", f"{best['eta']:.2f}")
    c3.metric("Optimal f", f"{best['f']:.2f}")

    table = []
    for row in rows:
        table.append({
            "f": row["f"],
            "chosen region": row["region"],
            "representative eta": row["eta"],
            "minimum J": row["value"],
            "J1": row["E"][0],
            "J2": row["E"][1],
            "J3": row["E"][2],
            "J4": row["E"][3],
        })
    st.dataframe(pd.DataFrame(table), use_container_width=True)
    st.info(
        "The analytical result is the two-step policy. The displayed η is a "
        "representative point on the discrete action grid for the selected region."
    )

with rl_tab:
    st.write(
        "This tab trains a small user-specific DQN for interactive exploration. "
        "It is not the full paper-grid training run."
    )
    episodes = st.slider("Training episodes", 25, 500, 150, 25)
    updates = st.slider("Updates per episode", 1, 30, 10, 1)
    seed = st.number_input("Seed", 0, 10000, 0, 1)

    if st.button("Train DQN", type="primary"):
        with st.spinner("Training on CPU..."):
            run = train_single_user(
                params=params,
                user_type=user_type,
                eta_grid=eta_grid,
                f_grid=f_grid,
                n_episodes=episodes,
                updates_per_episode=updates,
                seed=int(seed),
                device="cpu",
            )
        st.session_state["rl_run"] = run
        st.session_state["rl_signature"] = current_signature

    run = st.session_state.get("rl_run")
    run_signature = st.session_state.get("rl_signature")

    if run is not None and run_signature != current_signature:
        st.warning("The settings have changed since this DQN was trained. Retrain to evaluate the current settings.")
    elif run is not None:
        action = greedy_action(
            run["agent"], run["action_grid"], DeltaH_t=DeltaH_t, T_t=T_t
        )
        action["region"] = eta_to_region(action["eta"], DeltaH_t, kappa1, kappa2)
        best, _ = choose_analytic_action(
            delta_H_user=delta_H_user,
            delta_T_user=delta_T_user,
            DeltaH_t=DeltaH_t,
            T_t=T_t,
            H_0=H_bar,
            k1=kappa1,
            k2=kappa2,
            gamma=gamma,
            lam=lam,
            delta_P=delta_P,
            eta_grid=eta_grid,
            f_grid=f_grid,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("DQN choice")
            st.write({
                "eta": action["eta"],
                "f": action["f"],
                "region": action["region"],
                "Q": round(action["q"], 5),
            })
        with c2:
            st.subheader("Analytical choice")
            st.write({
                "eta": best["eta"],
                "f": best["f"],
                "region": best["region"],
                "J": round(best["value"], 5),
            })

        fig = plt.figure(figsize=(7, 3.5))
        plt.plot(run["reward_curve"])
        plt.xlabel("Episode")
        plt.ylabel("Episode reward")
        plt.title("DQN training reward")
        st.pyplot(fig, clear_figure=True)
    else:
        st.info("Press **Train DQN** to train a model for the selected user type.")

with maps_tab:
    n = st.select_slider("Grid size", [5, 7, 9, 11, 15, 21], value=11)
    delta_H_vals = np.linspace(0.0, H_bar, n)
    delta_T_vals = np.linspace(0.0, 1.0, n)
    maps = analytic_user_type_map(
        delta_H_vals=delta_H_vals,
        delta_T_vals=delta_T_vals,
        DeltaH_t=DeltaH_t,
        T_t=T_t,
        H_0=H_bar,
        k1=kappa1,
        k2=kappa2,
        gamma=gamma,
        lam=lam,
        delta_P=delta_P,
        eta_grid=eta_grid,
        f_grid=f_grid,
    )

    
    X, Y = np.meshgrid(delta_H_vals, delta_T_vals)

    fig, axes = plt.subplots(
        1, 2, figsize=(10.5, 3.8),
        constrained_layout=True
    )
    
    # Frequency map
    cmap_f = ListedColormap([
        "#440154", "#3b528b", "#21918c",
        "#5ec962", "#fde725"
    ])
    norm_f = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
        cmap_f.N
    )


    f_idx = np.rint(maps["f"] * 4).astype(int)

    im1 = axes[0].pcolormesh(
        X, Y, f_idx, cmap=cmap_f,
        norm=norm_f, shading="auto"
    )
    axes[0].set_title(r"Short-horizon Selected $f$")
    
    cbar1 = fig.colorbar(
        im1, ax=axes[0], ticks=range(5)
    )
    cbar1.set_ticklabels([
        "0.00", "0.25", "0.50", "0.75", "1.00"
    ])
    
    # Threshold-region map
    cmap_eta = plt.get_cmap("magma")
    
    def sample_color(x):
        x = np.clip(x, 0.1, 0.9)
        return cmap_eta((x - 0.1) / 0.8)
    
    cmap_regions = ListedColormap([
        sample_color(kappa1 * DeltaH_t),
        sample_color(DeltaH_t),
        sample_color(kappa2 * DeltaH_t),
        sample_color(0.9)
    ])
    norm_regions = BoundaryNorm(
        [0.5, 1.5, 2.5, 3.5, 4.5],
        cmap_regions.N
    )
    
    im2 = axes[1].pcolormesh(
        X, Y, maps["region"],
        cmap=cmap_regions,
        norm=norm_regions,
        shading="auto"
    )
    axes[1].set_title(r"Short-horizon Selected $\eta$")
    
    cbar2 = fig.colorbar(
        im2, ax=axes[1], ticks=[1, 2, 3, 4]
    )
    cbar2.set_ticklabels(["R1", "R2", "R3", "R4"])
    
    for ax in axes:
        ax.set_xlabel(r"$\delta_H$")
        ax.set_ylabel(r"$\delta_T$")
    
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)





    # X, Y = np.meshgrid(delta_H_vals, delta_T_vals)
    # c1, c2 = st.columns(2)

    # with c1:
    #     fig = plt.figure(figsize=(5.5, 4))
    #     im = plt.pcolormesh(X, Y, maps["f"], shading="auto")
    #     plt.xlabel("δ_H")
    #     plt.ylabel("δ_T")
    #     plt.title("Analytical optimal f")
    #     plt.colorbar(im)
    #     st.pyplot(fig, clear_figure=True)

    # with c2:
    #     fig = plt.figure(figsize=(5.5, 4))
    #     im = plt.pcolormesh(
    #         X, Y, maps["region"], shading="auto", vmin=1, vmax=4
    #     )
    #     plt.xlabel("δ_H")
    #     plt.ylabel("δ_T")
    #     plt.title("Analytical η-region")
    #     plt.colorbar(im, ticks=[1, 2, 3, 4])
    #     st.pyplot(fig, clear_figure=True)


@st.cache_data(show_spinner=False)
def get_rl_policy_maps(delta_h, trust):
    checkpoint_dir = (
        Path(__file__).resolve().parent
        / "pretrained" / "seed0"
    )

    return evaluate_user_specific_policy_map(
        output_dir=str(checkpoint_dir),
        base_tag="fdisc_usergrid",
        delta_H_vals=np.linspace(0, 1, 11),
        delta_T_vals=np.linspace(0, 1, 11),
        DeltaH_t_fixed=delta_h,
        T_t_fixed=trust,
        device="cpu",
    )


with rl_maps_tab:
    st.subheader("Pretrained RL policy")

    st.caption(
        "Pretrained user-specific DQN agents "
        "using the main paper setting (seed 0)."
    )

    rl_delta_h = st.slider(
        "Current health loss",
        0.0, 1.0, 0.2, 0.01,
        key="rl_map_delta_h"
    )

    rl_trust = st.slider(
        "Current trust",
        0.0, 1.0, 0.5, 0.01,
        key="rl_map_trust"
    )

    with st.spinner("Evaluating pretrained models..."):
        rl_maps = get_rl_policy_maps(
            rl_delta_h, rl_trust
        )

    if rl_maps["missing_ckpts"]:
        st.warning(
            f"Missing {len(rl_maps['missing_ckpts'])} "
            "pretrained checkpoints."
        )

    else:
        X, Y = np.meshgrid(
            np.linspace(0, 1, 11),
            np.linspace(0, 1, 11)
        )

        fig, axes = plt.subplots(
            1, 2, figsize=(10.5, 3.8),
            constrained_layout=True
        )

        # Discrete frequency map
        cmap_f = ListedColormap([
            "#440154", "#3b528b", "#21918c",
            "#5ec962", "#fde725"
        ])

        norm_f = BoundaryNorm(
            [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
            cmap_f.N
        )

        f_idx = np.rint(
            rl_maps["f"] * 4
        ).astype(int)

        im1 = axes[0].pcolormesh(
            X, Y, f_idx,
            cmap=cmap_f,
            norm=norm_f,
            shading="auto"
        )

        axes[0].set_title(r"RL-selected $f$")

        cbar1 = fig.colorbar(
            im1, ax=axes[0], ticks=range(5)
        )

        cbar1.set_ticklabels([
            "0.00", "0.25", "0.50",
            "0.75", "1.00"
        ])

        # Threshold map
        im2 = axes[1].pcolormesh(
            X, Y, rl_maps["eta"],
            cmap="magma",
            vmin=0.1,
            vmax=0.9,
            shading="auto"
        )

        axes[1].set_title(r"RL-selected $\eta$")

        fig.colorbar(
            im2, ax=axes[1],
            ticks=np.linspace(0.1, 0.9, 9)
        )

        for ax in axes:
            ax.set_xlabel(r"$\delta_H$")
            ax.set_ylabel(r"$\delta_T$")

        st.pyplot(fig, clear_figure=True)
        plt.close(fig)
