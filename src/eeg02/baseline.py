"""L10(b): ham genlik istatistikleriyle lojistik regresyon referansı (çalıştırma Faz 4'te)."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def amplitude_features(X: np.ndarray) -> np.ndarray:
    """[std, min, max] — ham (ön işlenmemiş) sinyal, örnek başına."""
    return np.stack([X.std(1), X.min(1), X.max(1)], axis=1)


def fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0) -> np.ndarray:
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))
    clf.fit(amplitude_features(Xtr), ytr)  # ölçekleyici yalnız eğitimden öğrenilir
    return clf.predict(amplitude_features(Xte))
