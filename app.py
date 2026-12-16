import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from dp_fedavg_engine import run_dp_federated_benchmark
from federated_silos import create_non_iid_federated_silos

st.set_page_config(
    page_title="Differentially Private Federated Learning (DP-FedAvg)",
    page_icon="🔐",
    layout="wide",
)

st.title("🔐 Differentially Private Federated Learning (DP-FedAvg) & RDP Accountant")
st.markdown(
    "Privacy-preserving distributed machine learning engine built with **Python**, **NumPy**,"
    " **Scikit-Learn**, **Pandas**, **Matplotlib**, and **Streamlit** featuring **Non-IID"
    " Dirichlet data silos**, per-client **$L_2$ update clipping**, **calibrated Gaussian"
    " noise injection**, and **Rényi Differential Privacy ($\\epsilon, \\delta$)** budget tracking."
)

with st.sidebar:
  st.header("Differential Privacy & Federation Controls")
  noise_sigma = st.slider("Gaussian Noise Multiplier (σ)", 0.4, 2.5, 1.1, 0.1)
  clip_norm = st.slider("L2 Update Clipping Threshold (C)", 0.4, 2.5, 1.2, 0.1)
  n_rounds = st.slider("Federated Communication Rounds (T)", 10, 40, 25, 5)
  dirichlet_alpha = st.slider("Non-IID Dirichlet Concentration (α)", 0.15, 2.0, 0.45, 0.05)

silos, X_test, y_test, silo_df = create_non_iid_federated_silos(
    n_clients=6, n_total_samples=4200, dirichlet_alpha=dirichlet_alpha, seed=42
)
res = run_dp_federated_benchmark(
    silos=silos,
    X_test=X_test,
    y_test=y_test,
    noise_multiplier=noise_sigma,
    clip_norm=clip_norm,
    n_rounds=n_rounds,
    target_delta=1e-5,
    seed=42,
)
rounds_df = res["rounds_df"]
pareto_df = res["pareto_df"]
silo_df["dp_global_roc_auc"] = res["silo_dp_aucs"]

m1, m2, m3, m4 = st.columns(4)
m1.metric("DP-FedAvg Global ROC-AUC", f"{res['final_dp_auc']:.4f}")
m2.metric("Vanilla FedAvg (No DP) AUC", f"{res['final_vanilla_auc']:.4f}")
m3.metric(
    "Cumulative Privacy Budget (ε)",
    f"ε = {res['final_epsilon']:.2f}",
    delta="δ = 1e-5 (RDP Tight Bound)",
)
m4.metric("Privacy Utility Retention", f"{res['utility_retention_pct']:.1f}%")

col_conv, col_eps = st.columns([1.15, 1.0])

with col_conv:
  st.subheader("1. Federated Convergence: Vanilla FedAvg vs. DP-FedAvg")
  fig1, ax1 = plt.subplots(figsize=(6.5, 4.2), dpi=150)
  ax1.plot(
      rounds_df["round"],
      rounds_df["vanilla_auc"],
      color="#2563eb",
      linewidth=2.3,
      label="Vanilla FedAvg (ε = ∞, Unclipped)",
  )
  ax1.plot(
      rounds_df["round"],
      rounds_df["dp_auc"],
      color="#10b981",
      marker="o",
      markersize=4,
      linewidth=2.3,
      label=f"DP-FedAvg (σ={noise_sigma}, C={clip_norm})",
  )
  ax1.set_xlabel("Federated Communication Round (t)")
  ax1.set_ylabel("Global Out-of-Sample ROC-AUC")
  ax1.set_ylim(0.55, 0.98)
  ax1.set_title("Model Utility Convergence Under Gaussian DP Noise", fontsize=10.5, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.5, loc="lower right")
  plt.tight_layout()
  st.pyplot(fig1)

with col_eps:
  st.subheader("2. Rényi Differential Privacy (RDP) Budget Accumulation")
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.2), dpi=150)
  ax2.plot(
      rounds_df["round"],
      rounds_df["cumulative_epsilon"],
      color="#dc2626",
      linewidth=2.4,
      label="Cumulative Privacy Loss ε(t) at δ = 10⁻⁵",
  )
  ax2.fill_between(
      rounds_df["round"],
      0,
      rounds_df["cumulative_epsilon"],
      color="#dc2626",
      alpha=0.14,
  )
  ax2.set_xlabel("Federated Communication Round (t)")
  ax2.set_ylabel("Privacy Budget Spent (ε)")
  ax2.set_title("Subsampled Gaussian Mechanism Composition", fontsize=10.5, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.5, loc="upper left")
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

col_par, col_tbl = st.columns([1.05, 1.15])

with col_par:
  st.subheader("3. Privacy-Utility Pareto Frontier Across Noise Multipliers")
  fig3, ax3 = plt.subplots(figsize=(6.2, 3.8), dpi=150)
  ax3.plot(
      pareto_df["final_epsilon"],
      pareto_df["final_roc_auc"],
      marker="s",
      markersize=7,
      linewidth=2.3,
      color="#7c3aed",
  )
  for _, row in pareto_df.iterrows():
    ax3.annotate(
        f"σ={row['noise_sigma']:.2f}",
        (row["final_epsilon"], row["final_roc_auc"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
    )
  ax3.set_xlabel("Total Privacy Budget ε (Lower = Stronger Privacy)")
  ax3.set_ylabel("Final Federated ROC-AUC (Higher = Better Utility)")
  ax3.set_title("Empirical Privacy-Utility Trade-Off Curve", fontsize=10.4, fontweight="bold")
  ax3.grid(True, linestyle="--", alpha=0.35)
  plt.tight_layout()
  st.pyplot(fig3)

with col_tbl:
  st.subheader("4. Decentralized Non-IID Institutional Silos Audit")
  st.dataframe(silo_df, use_container_width=True, hide_index=True)
