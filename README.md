# Differentially Private Federated Learning (DP-FedAvg) & RDP Accountant

A privacy-preserving distributed machine learning engine built with **Python**, **NumPy**, **Scikit-Learn**, **Pandas**, **Matplotlib**, and **Streamlit** that trains neural models across **Non-IID Dirichlet institutional silos**, bounds individual client sensitivity via **$L_2$ gradient clipping** and **calibrated Gaussian noise**, and tracks exact cumulative privacy budgets ($\epsilon, \delta$) through a **Rényi Differential Privacy (RDP) Accountant**.

🚀 **Live Demo:** [Try the DP-FedAvg & Rényi Privacy Console Here](https://oscar-dp-federated-learning.streamlit.app/)

## Modular Federated Privacy & RDP Accounting Architecture
```mermaid
flowchart LR
    A["Non-IID Data Silos (K = 6)<br/>Dirichlet Partitioned Local Datasets"] --> B["Local Client SGD<br/>Private Weight Delta Δw_k"]
    B --> C["L2 Sensitivity Clipping<br/>Δw_k / max(1, ||Δw_k||₂ / C)"]
    C --> D["Secure FedAvg + Gaussian Noise<br/>N(0, σ²C²I) / K Aggregation"]
    D --> E["Rényi DP (RDP) Accountant<br/>Exact (ε, δ) Budget & Pareto Curve"]
```

## Project Structure
* `src/federated_silos.py` — Partitions institutional datasets across decentralized client silos using configurable **Non-IID Dirichlet distributions** ($\alpha$) while keeping raw client records strictly isolated on-premise.
* `src/dp_fedavg_engine.py` — Implements a NumPy multi-layer perceptron trained under both **Vanilla FedAvg** and **DP-FedAvg**, enforces per-client $L_2$ update clipping, injects calibrated Gaussian noise, tracks tight $(\epsilon, \delta)$ composition via **Rényi Differential Privacy (RDP)**, and sweeps noise multipliers ($\sigma$) to map the **Privacy-Utility Pareto Frontier**.
* `app.py` — Interactive Streamlit privacy workstation with sliders for Gaussian noise multiplier ($\sigma$), $L_2$ clipping threshold ($C$), communication rounds ($T$), and Non-IID Dirichlet concentration ($\alpha$), rendering convergence curves, cumulative $\epsilon(t)$ tracking, Pareto frontiers, and per-silo audit metrics.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Formal $(\epsilon, \delta)$-DP Guarantees via RDP:** Converts subsampled Gaussian mechanism Rényi divergences across communication rounds into tight $(\epsilon, \delta)$ privacy bounds without loose naive composition.
* **Non-IID Institutional Resilience:** Evaluates global out-of-sample ROC-AUC and per-silo generalization when client label distributions and feature shifts vary significantly across institutions.
* **Empirical Privacy-Utility Pareto Frontier:** Quantifies exact utility retention against unclipped Vanilla FedAvg across privacy budgets from strict ($\sigma = 2.20$) to moderate ($\sigma = 0.45$).

<img width="932" height="362" alt="image" src="https://github.com/user-attachments/assets/576f1892-aef8-43a1-9547-c927bf10f931" />
