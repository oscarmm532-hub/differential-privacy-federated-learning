import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler


def create_non_iid_federated_silos(
    n_clients: int = 6,
    n_total_samples: int = 4200,
    dirichlet_alpha: float = 0.45,
    seed: int = 42,
) -> tuple[list[dict], np.ndarray, np.ndarray, pd.DataFrame]:
  """Genera silos institucionales descentralizados con particionamiento Non-IID Dirichlet."""
  rng = np.random.default_rng(seed)

  X, y = make_classification(
      n_samples=n_total_samples,
      n_features=12,
      n_informative=8,
      n_redundant=2,
      n_clusters_per_class=2,
      weights=[0.65, 0.35],
      class_sep=1.25,
      flip_y=0.03,
      random_state=seed,
  )

  scaler = StandardScaler()
  X = scaler.fit_transform(X)

  # Separar 20% como conjunto de auditoría global centralizada (nunca visto en entrenamiento)
  n_test = int(n_total_samples * 0.20)
  perm = rng.permutation(n_total_samples)
  test_idx = perm[:n_test]
  train_idx = perm[n_test:]

  X_test, y_test = X[test_idx], y[test_idx]
  X_train, y_train = X[train_idx], y[train_idx]

  # Particionamiento Non-IID por clase mediante distribución de Dirichlet
  idx_class_0 = np.where(y_train == 0)[0]
  idx_class_1 = np.where(y_train == 1)[0]
  rng.shuffle(idx_class_0)
  rng.shuffle(idx_class_1)

  props_0 = rng.dirichlet(np.repeat(dirichlet_alpha, n_clients))
  props_1 = rng.dirichlet(np.repeat(dirichlet_alpha, n_clients))

  splits_0 = np.split(idx_class_0, (np.cumsum(props_0)[:-1] * len(idx_class_0)).astype(int))
  splits_1 = np.split(idx_class_1, (np.cumsum(props_1)[:-1] * len(idx_class_1)).astype(int))

  silo_names = [
      "Silo-01 (North-Bank)",
      "Silo-02 (Euro-FinTech)",
      "Silo-03 (Andes-Credit)",
      "Silo-04 (Pacific-Core)",
      "Silo-05 (Metro-Clearing)",
      "Silo-06 (Apex-Vault)",
  ]

  silos = []
  summary_rows = []
  for cid in range(n_clients):
    c_indices = np.concatenate([splits_0[cid], splits_1[cid]])
    if len(c_indices) < 20:
      # Garantizar mínimo operativo de muestras por silo
      extra = rng.choice(len(y_train), size=25, replace=False)
      c_indices = np.unique(np.concatenate([c_indices, extra]))
    rng.shuffle(c_indices)

    X_c = X_train[c_indices]
    y_c = y_train[c_indices]
    name = silo_names[cid] if cid < len(silo_names) else f"Silo-{cid+1:02d}"

    silos.append({
        "client_id": cid,
        "silo_name": name,
        "X": X_c,
        "y": y_c,
    })
    summary_rows.append({
        "silo_name": name,
        "local_records": int(len(y_c)),
        "positive_rate_pct": round(float(np.mean(y_c) * 100.0), 2),
        "feature_shift_norm": round(float(np.linalg.norm(np.mean(X_c, axis=0))), 3),
    })

  return silos, X_test, y_test, pd.DataFrame(summary_rows)
