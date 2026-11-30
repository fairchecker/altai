"""Milestone 4: write-plasticity gates and matched-budget evaluation.

Feature vector (fixed order, computed against pre-write memory M_-t):
  0 confidence, 1 ambiguity margin, 2 reliability, 3 existing record,
  4 |world reward|, 5 signed world reward, 6 Delta-P, 7 state transition,
  8 multi-valued.

The shadow buffer logs M_-t features and post-hoc utility labels; the MLP is
therefore trained leave-one-write-out with respect to the memory state that
produced each feature row.  No gate receives query feedback as a write reward.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

FEATURE_NAMES = (
    "confidence",
    "margin",
    "reliability",
    "existing",
    "abs_reward",
    "signed_reward",
    "delta_p",
    "state_transition",
    "multi_valued",
)


def heuristic_score(features: np.ndarray) -> float:
    f = np.asarray(features, dtype=np.float64).reshape(-1)
    return float(
        1.5 * f[4]  # world-outcome salience
        + 0.8 * max(0.0, f[6])  # contingency support
        + 0.25 * (1.0 - min(1.0, f[3]))  # novelty
        - 0.20 * f[0]  # do not rewrite high-confidence duplicates
    )


class HeuristicGate:
    """Reward/salience heuristic; the ablation anchor for M4."""

    def __init__(self, threshold: float = 0.55) -> None:
        self.threshold = float(threshold)

    def __call__(self, features: np.ndarray) -> bool:
        return heuristic_score(features) >= self.threshold

    @property
    def name(self) -> str:
        return "HeuristicGate"


class RateMatchedRandom:
    """Random gate with the same expected write rate as a reference gate."""

    def __init__(self, rate: float, seed: int = 0) -> None:
        self.rate = float(np.clip(rate, 0.0, 1.0))
        self._rng = np.random.default_rng(seed)

    def __call__(self, features: np.ndarray) -> bool:
        return bool(self._rng.random() < self.rate)

    @property
    def name(self) -> str:
        return "RateMatchedRandom"


@dataclass
class ShadowBuffer:
    """M_-t feature rows with post-hoc utility labels."""

    features: List[np.ndarray] = field(default_factory=list)
    labels: List[int] = field(default_factory=list)

    def add(self, features: np.ndarray, label: int) -> None:
        self.features.append(np.asarray(features, dtype=np.float64).reshape(-1))
        self.labels.append(int(label))

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self.features:
            raise ValueError("empty shadow buffer")
        return np.stack(self.features, axis=0), np.asarray(self.labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.features)


def _require_torch():
    try:
        import torch
        from torch import nn
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("PyTorch is required for ShadowMLPGate") from exc
    # Tiny MLPs are dominated by thread-pool overhead if this is left at nproc.
    torch.set_num_threads(1)
    return torch, nn


class ShadowMLPGate:
    """Supervised MLP over shadow-buffer M_-t features (experimental)."""

    def __init__(self, hidden: int = 16, seed: int = 0, lr: float = 0.02) -> None:
        self.hidden = int(hidden)
        self.seed = int(seed)
        self.lr = float(lr)
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self._model = None

    def fit(
        self,
        buffer: ShadowBuffer,
        *,
        epochs: int = 200,
        weight_decay: float = 1e-3,
    ) -> "ShadowMLPGate":
        torch, nn = _require_torch()
        X, y = buffer.arrays()
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std < 1e-8, 1.0, std)
        Xs = (X - self.mean) / self.std

        torch.manual_seed(self.seed)
        model = nn.Sequential(
            nn.Linear(X.shape[1], self.hidden),
            nn.ReLU(),
            nn.Linear(self.hidden, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )
        opt = torch.optim.Adam(model.parameters(), lr=self.lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        xt = torch.tensor(Xs, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        model.train()
        for _ in range(int(epochs)):
            opt.zero_grad()
            logits = model(xt).squeeze(-1)
            loss = loss_fn(logits, yt)
            loss.backward()
            opt.step()
        model.eval()
        self._model = model
        return self

    def predict_proba_batch(self, features: np.ndarray) -> np.ndarray:
        if self._model is None or self.mean is None or self.std is None:
            raise RuntimeError("gate is not fitted")
        torch, _ = _require_torch()
        X = np.asarray(features, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Xs = (X - self.mean) / self.std
        with torch.no_grad():
            logits = self._model(torch.tensor(Xs, dtype=torch.float32)).squeeze(-1).numpy()
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_proba(self, features: np.ndarray) -> float:
        return float(self.predict_proba_batch(np.asarray(features).reshape(1, -1))[0])

    def select_top_k(self, features: np.ndarray, k: int) -> np.ndarray:
        probs = self.predict_proba_batch(features)
        k = int(min(max(0, k), len(probs)))
        return np.argsort(probs)[::-1][:k]

    def __call__(self, features: np.ndarray) -> bool:
        return self.predict_proba(features) >= 0.5

    @property
    def name(self) -> str:
        return "ShadowMLPGate"


class ReinforceGate:
    """Bernoulli policy trained with REINFORCE (optional track)."""

    def __init__(self, n_features: int = 9, hidden: int = 16, seed: int = 0, lr: float = 0.01) -> None:
        torch, nn = _require_torch()
        self.seed = int(seed)
        self.lr = float(lr)
        torch.manual_seed(seed)
        self._model = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self._opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        self._rng = np.random.default_rng(seed)

    def proba(self, features: np.ndarray) -> float:
        torch, _ = _require_torch()
        with torch.no_grad():
            logit = self._model(torch.tensor(np.asarray(features, dtype=np.float32).reshape(1, -1)))
            return float(torch.sigmoid(logit).item())

    def _log_prob(self, features: np.ndarray, action: float):
        torch, _ = _require_torch()
        logit = self._model(torch.tensor(np.asarray(features, dtype=np.float32).reshape(1, -1))).squeeze(-1)
        dist = torch.distributions.Bernoulli(logits=logit)
        return dist.log_prob(torch.tensor([action], dtype=torch.float32)).sum()

    def act(self, features: np.ndarray) -> Tuple[int, float]:
        p = self.proba(features)
        a = int(self._rng.random() < p)
        return a, p

    def update(self, features: np.ndarray, action: int, reward: float, baseline: float = 0.0) -> None:
        torch, _ = _require_torch()
        self._opt.zero_grad()
        logp = self._log_prob(features, float(action))
        loss = -logp * (float(reward) - float(baseline))
        loss.backward()
        self._opt.step()


def bootstrap_ci(
    diffs: Sequence[float],
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Percentile bootstrap CI for the mean of paired differences."""
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no differences")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = arr[rng.integers(0, arr.size, size=arr.size)].mean()
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(arr.mean()), lo, hi


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[int]) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    scores = []
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        scores.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores)) if scores else 0.0
