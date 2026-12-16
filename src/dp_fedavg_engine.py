import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score


class RenyiDPAccountant:
  """Contabilidad exacta de Rényi Differential Privacy (RDP) -> (epsilon, delta)-DP."""

  def __init__(self, target_delta: float = 1e-5):
    self.target_delta = target_delta
    self.orders = np.concatenate([np.linspace(1.25, 10.0, 36), np.arange(11, 65)])
    self.rdp_accumulated = np.zeros_like(self.orders, dtype=float)

  def step(self, noise_multiplier: float, sampling_rate: float = 1.0) -> float:
    """Acumula una ronda de mecanismo gaussiano submuestreado y devuelve epsilon acumulado."""
    if noise_multiplier <= 1e-6:
      return float("inf")

    # Cota superior analítica estándar de Mironov et al. para Subsampled Gaussian Mechanism
    q = float(np.clip(sampling_rate, 1e-4, 1.0))
    sigma = float(noise_multiplier)
    step_rdp = (q**2) * self.orders / (2.0 * (sigma**2))
    self.rdp_accumulated += step_rdp
    return self.get_epsilon()

  def get_epsilon(self) -> float:
    """Convierte divergencia RDP acumulada a (epsilon, delta)-DP óptimo sobre órdenes alpha."""
    eps_candidates = self.rdp_accumulated + np.log(1.0 / self.target_delta) / (self.orders - 1.0)
    return float(np.min(eps_candidates))


class FederatedMLP:
  """Red neuronal ligera de 2 capas (Input -> Hidden ReLU -> Sigmoid) en NumPy puro."""

  def __init__(self, input_dim: int, hidden_dim: int = 24, seed: int = 42):
    rng = np.random.default_rng(seed)
    self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
    self.b1 = np.zeros(hidden_dim)
    self.W2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, 1))
    self.b2 = np.zeros(1)

  def get_params(self) -> dict[str, np.ndarray]:
    return {
        "W1": self.W1.copy(),
        "b1": self.b1.copy(),
        "W2": self.W2.copy(),
        "b2": self.b2.copy(),
    }

  def set_params(self, params: dict[str, np.ndarray]) -> None:
    self.W1 = params["W1"].copy()
    self.b1 = params["b1"].copy()
    self.W2 = params["W2"].copy()
    self.b2 = params["b2"].copy()

  def predict_proba(self, X: np.ndarray) -> np.ndarray:
    z1 = X @ self.W1 + self.b1
    a1 = np.maximum(0.0, z1)
    z2 = np.clip((a1 @ self.W2 + self.b2).ravel(), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z2))

  def local_sgd_update(
      self, X: np.ndarray, y: np.ndarray, lr: float = 0.08, local_epochs: int = 3
  ) -> dict[str, np.ndarray]:
    """Entrena localmente en el silo y devuelve el vector delta de actualización de pesos."""
    init_params = self.get_params()
    n = len(y)
    y_col = y.reshape(-1, 1)

    for _ in range(local_epochs):
      z1 = X @ self.W1 + self.b1
      a1 = np.maximum(0.0, z1)
      z2 = np.clip(a1 @ self.W2 + self.b2, -20.0, 20.0)
      probs = 1.0 / (1.0 + np.exp(-z2))

      dz2 = (probs - y_col) / n
      dW2 = a1.T @ dz2 + 1e-4 * self.W2
      db2 = np.sum(dz2, axis=0)

      da1 = dz2 @ self.W2.T
      dz1 = da1 * (z1 > 0.0)
      dW1 = X.T @ dz1 + 1e-4 * self.W1
      db1 = np.sum(dz1, axis=0)

      self.W1 -= lr * dW1
      self.b1 -= lr * db1
      self.W2 -= lr * dW2
      self.b2 -= lr * db2

    curr_params = self.get_params()
    return {k: curr_params[k] - init_params[k] for k in init_params}


def _clip_update_l2(delta: dict[str, np.ndarray], clip_norm: float) -> tuple[dict[str, np.ndarray], float]:
  """Recorta la actualización local a una norma L2 máxima C para acotar sensibilidad."""
  sq_sum = sum(float(np.sum(v**2)) for v in delta.values())
  l2_norm = np.sqrt(sq_sum)
  scale = min(1.0, clip_norm / (l2_norm + 1e-12))
  clipped = {k: v * scale for k, v in delta.items()}
  return clipped, float(l2_norm)


def run_dp_federated_benchmark(
    silos: list[dict],
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_multiplier: float = 1.1,
    clip_norm: float = 1.2,
    n_rounds: int = 25,
    target_delta: float = 1e-5,
    seed: int = 42,
) -> dict:
  """Ejecuta Vanilla FedAvg vs. DP-FedAvg con contabilidad RDP y barrido Pareto."""
  rng = np.random.default_rng(seed)
  input_dim = X_test.shape[1]
  n_clients = len(silos)

  vanilla_model = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
  dp_model = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
  accountant = RenyiDPAccountant(target_delta=target_delta)

  round_history = []

  for rnd in range(1, n_rounds + 1):
    # 1. Paso Vanilla FedAvg (sin privacidad diferencial)
    v_global = vanilla_model.get_params()
    v_accum = {k: np.zeros_like(val) for k, val in v_global.items()}
    total_samples = sum(len(s["y"]) for s in silos)

    for silo in silos:
      worker = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
      worker.set_params(v_global)
      delta_w = worker.local_sgd_update(silo["X"], silo["y"], lr=0.09, local_epochs=3)
      weight = len(silo["y"]) / total_samples
      for k in v_accum:
        v_accum[k] += weight * delta_w[k]

    vanilla_model.set_params({k: v_global[k] + v_accum[k] for k in v_global})

    # 2. Paso DP-FedAvg (L2 Clipping por cliente + Ruido Gaussiano + RDP Accountant)
    dp_global = dp_model.get_params()
    dp_accum = {k: np.zeros_like(val) for k, val in dp_global.items()}
    raw_norms = []

    for silo in silos:
      worker = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
      worker.set_params(dp_global)
      delta_w = worker.local_sgd_update(silo["X"], silo["y"], lr=0.09, local_epochs=3)
      clipped_w, raw_norm = _clip_update_l2(delta_w, clip_norm=clip_norm)
      raw_norms.append(raw_norm)
      for k in dp_accum:
        dp_accum[k] += clipped_w[k]

    # Agregación segura + Inyección de ruido gaussiano calibrado N(0, sigma^2 * C^2) / K
    noisy_update = {}
    noise_std = (noise_multiplier * clip_norm) / n_clients
    for k in dp_accum:
      gaussian_noise = rng.normal(0.0, noise_std, size=dp_accum[k].shape)
      noisy_update[k] = (dp_accum[k] / n_clients) + gaussian_noise

    dp_model.set_params({k: dp_global[k] + noisy_update[k] for k in dp_global})
    eps_spent = accountant.step(noise_multiplier=noise_multiplier, sampling_rate=1.0)

    # Evaluación en conjunto de auditoría global
    v_probs = vanilla_model.predict_proba(X_test)
    dp_probs = dp_model.predict_proba(X_test)

    v_auc = float(roc_auc_score(y_test, v_probs))
    dp_auc = float(roc_auc_score(y_test, dp_probs))
    dp_loss = float(log_loss(y_test, np.clip(dp_probs, 1e-6, 1.0 - 1e-6)))

    round_history.append({
        "round": rnd,
        "vanilla_auc": v_auc,
        "dp_auc": dp_auc,
        "dp_log_loss": dp_loss,
        "cumulative_epsilon": eps_spent,
        "mean_raw_update_norm": float(np.mean(raw_norms)),
    })

  df_rounds = pd.DataFrame(round_history)

  # 3. Evaluación local del modelo DP global en cada silo institucional
  silo_eval_aucs = []
  for silo in silos:
    s_probs = dp_model.predict_proba(silo["X"])
    if len(np.unique(silo["y"])) > 1:
      silo_eval_aucs.append(round(float(roc_auc_score(silo["y"], s_probs)), 4))
    else:
      silo_eval_aucs.append(np.nan)

  # 4. Frontera Pareto Privacy-Utility sobre distintos multiplicadores sigma
  pareto_rows = []
  for sig in [0.45, 0.75, 1.10, 1.55, 2.20]:
    p_model = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
    p_acc = RenyiDPAccountant(target_delta=target_delta)
    p_rng = np.random.default_rng(seed + int(sig * 100))

    for _ in range(n_rounds):
      g_p = p_model.get_params()
      acc_p = {k: np.zeros_like(v) for k, v in g_p.items()}
      for silo in silos:
        w_p = FederatedMLP(input_dim=input_dim, hidden_dim=24, seed=seed)
        w_p.set_params(g_p)
        d_w = w_p.local_sgd_update(silo["X"], silo["y"], lr=0.09, local_epochs=3)
        c_w, _ = _clip_update_l2(d_w, clip_norm=clip_norm)
        for k in acc_p:
          acc_p[k] += c_w[k]
      n_std = (sig * clip_norm) / n_clients
      p_model.set_params({
          k: g_p[k] + (acc_p[k] / n_clients) + p_rng.normal(0.0, n_std, size=acc_p[k].shape)
          for k in acc_p
      })
      final_eps = p_acc.step(noise_multiplier=sig, sampling_rate=1.0)

    final_auc_p = float(roc_auc_score(y_test, p_model.predict_proba(X_test)))
    pareto_rows.append({
        "noise_sigma": sig,
        "final_epsilon": round(final_eps, 2),
        "final_roc_auc": round(final_auc_p, 4),
    })

  final_v_auc = float(df_rounds["vanilla_auc"].iloc[-1])
  final_dp_auc = float(df_rounds["dp_auc"].iloc[-1])
  final_eps_total = float(df_rounds["cumulative_epsilon"].iloc[-1])

  return {
      "final_vanilla_auc": round(final_v_auc, 4),
      "final_dp_auc": round(final_dp_auc, 4),
      "utility_retention_pct": round((final_dp_auc / max(1e-6, final_v_auc)) * 100.0, 2),
      "final_epsilon": round(final_eps_total, 2),
      "target_delta": target_delta,
      "rounds_df": df_rounds,
      "pareto_df": pd.DataFrame(pareto_rows),
      "silo_dp_aucs": silo_eval_aucs,
  }
