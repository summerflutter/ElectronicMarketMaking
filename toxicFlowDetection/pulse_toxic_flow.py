from __future__ import annotations

"""
A practical, self-contained implementation inspired by
"Detecting Toxic Flow" (Cartea, Duran-Martin, Sánchez-Betancourt, arXiv:2312.05827).

What this file includes
-----------------------
1) Toxicity labeling utilities for broker-client trades.
2) A projection-based online neural net classifier (PULSE-style).
3) Warmup training + SVD subspace extraction.
4) Fully online EKF-style updates for the projected hidden parameters and the last layer.
5) A small synthetic demo.

Important note
--------------
The paper's exact update equations (Theorem 2, Eqs. 4.7-4.10) are not reproduced here.
This implementation is a faithful engineering approximation of the paper's idea:
- split last layer vs. hidden layers,
- project hidden parameters onto a low-dimensional affine subspace,
- run fast Bayesian / EKF-style sequential updates on the reduced state.

It is designed to be usable on your own data pipeline, not to exactly reproduce the authors'
private-dataset results.
"""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# =========================
# Utilities
# =========================


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================
# Toxicity labels
# =========================


def label_toxic_trade(
    side: str,
    trade_time_idx: int,
    ask: np.ndarray,
    bid: np.ndarray,
    horizon_steps: int,
) -> int:
    """
    Label one trade as toxic / benign using the paper's definition.

    For a client buy from the broker at time t (client buys at ask[t]), the trade is toxic if
    within the horizon the best bid exceeds the trade-time ask.

    For a client sell to the broker at time t (client sells at bid[t]), the trade is toxic if
    within the horizon the best ask falls below the trade-time bid.

    Parameters
    ----------
    side : {'buy', 'sell'}
    trade_time_idx : int
        Index into ask/bid arrays.
    ask, bid : np.ndarray
        Best ask / bid path sampled on a common grid.
    horizon_steps : int
        Number of future samples to inspect.
    """
    end = min(len(ask), trade_time_idx + horizon_steps + 1)
    if side.lower() == "buy":
        entry = ask[trade_time_idx]
        return int(np.any(bid[trade_time_idx + 1 : end] > entry))
    if side.lower() == "sell":
        entry = bid[trade_time_idx]
        return int(np.any(ask[trade_time_idx + 1 : end] < entry))
    raise ValueError("side must be 'buy' or 'sell'")


# =========================
# MLP backbone
# =========================


class FeatureMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int], feature_dim: int):
        super().__init__()
        dims = [input_dim, *hidden_dims, feature_dim]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FullMLPClassifier(nn.Module):
    """Warmup model used before projecting the hidden-layer parameters."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], feature_dim: int):
        super().__init__()
        self.feature_extractor = FeatureMLP(input_dim, hidden_dims, feature_dim)
        self.last = nn.Linear(feature_dim, 1)

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        phi = self.feature_extractor(x)
        return self.last(phi).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x))


# =========================
# Parameter flattening helpers
# =========================


def flatten_params(module: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


@torch.no_grad()
def unflatten_params_(module: nn.Module, flat: torch.Tensor) -> None:
    cursor = 0
    for p in module.parameters():
        n = p.numel()
        p.copy_(flat[cursor : cursor + n].view_as(p))
        cursor += n
    if cursor != flat.numel():
        raise ValueError("Flat parameter vector length mismatch")


# =========================
# PULSE-style online model
# =========================


@dataclass
class WarmupState:
    offset_hidden: torch.Tensor
    projection: torch.Tensor
    hidden_mean0: torch.Tensor
    hidden_cov0: torch.Tensor
    beta_mean0: torch.Tensor
    beta_cov0: torch.Tensor
    feature_dim: int
    hidden_param_dim: int


class ProjectedFeatureNet(nn.Module):
    """
    Hidden parameters are represented as
        theta = offset + projection @ z
    where z is the online state in a low-dimensional subspace.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        feature_dim: int,
        offset_hidden: torch.Tensor,
        projection: torch.Tensor,
    ):
        super().__init__()
        self.backbone = FeatureMLP(input_dim, hidden_dims, feature_dim)
        self.hidden_param_dim = flatten_params(self.backbone).numel()
        if offset_hidden.numel() != self.hidden_param_dim:
            raise ValueError("offset_hidden has wrong dimension")
        if projection.shape[0] != self.hidden_param_dim:
            raise ValueError("projection has wrong number of rows")
        self.register_buffer("offset_hidden", offset_hidden.detach().clone())
        self.register_buffer("projection", projection.detach().clone())

    @torch.no_grad()
    def set_subspace_state_(self, z: torch.Tensor) -> None:
        theta = self.offset_hidden + self.projection @ z
        unflatten_params_(self.backbone, theta)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        self.set_subspace_state_(z)
        return self.backbone(x)


class PulseBinaryClassifier:
    """
    Practical PULSE-style classifier.

    State vector = [z, beta]
        z    : low-rank hidden-layer coordinates
        beta : last-layer weights and bias

    Update rule
    -----------
    We use an EKF-style Bernoulli/logistic update:
        p = sigmoid(f(state; x))
        J = d p / d state
        S = J P J^T + R,  where R ~= p(1-p) + eps
        K = P J^T / S
        m <- m + K (y - p)
        P <- P - K S K^T

    This is not a verbatim transcription of the paper's theorem, but it follows the same
    projection + Bayesian sequential-update design.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        warmup_state: WarmupState,
        device: str = "cpu",
        process_noise: float = 1e-6,
        jitter: float = 1e-6,
    ):
        self.device = torch.device(device)
        self.input_dim = input_dim
        self.feature_dim = warmup_state.feature_dim
        self.hidden_dims = tuple(hidden_dims)
        self.process_noise = process_noise
        self.jitter = jitter

        self.feature_model = ProjectedFeatureNet(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            feature_dim=warmup_state.feature_dim,
            offset_hidden=warmup_state.offset_hidden.to(self.device),
            projection=warmup_state.projection.to(self.device),
        ).to(self.device)

        self.z_dim = warmup_state.hidden_mean0.numel()
        self.beta_dim = warmup_state.beta_mean0.numel()
        self.state_dim = self.z_dim + self.beta_dim

        self.state_mean = torch.cat(
            [warmup_state.hidden_mean0, warmup_state.beta_mean0]
        ).to(self.device)
        hidden_cov = warmup_state.hidden_cov0
        beta_cov = warmup_state.beta_cov0
        self.state_cov = torch.block_diag(hidden_cov, beta_cov).to(self.device)

    @property
    def z_mean(self) -> torch.Tensor:
        return self.state_mean[: self.z_dim]

    @property
    def beta_mean(self) -> torch.Tensor:
        return self.state_mean[self.z_dim :]

    def _predict_prob_with_grad(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        state = self.state_mean.detach().clone().requires_grad_(True)
        z = state[: self.z_dim]
        beta = state[self.z_dim :]

        phi = self.feature_model.forward(x.unsqueeze(0), z).squeeze(0)
        w = beta[: self.feature_dim]
        b = beta[self.feature_dim]
        logit = torch.dot(w, phi) + b
        p = torch.sigmoid(logit)

        grad = torch.autograd.grad(p, state, retain_graph=False, create_graph=False)[0]
        return p.detach(), grad.detach()

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(X, np.ndarray):
            X_t = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        else:
            X_t = X.to(self.device, dtype=torch.float32)
        probs = []
        for i in range(X_t.shape[0]):
            z = self.z_mean
            beta = self.beta_mean
            phi = self.feature_model.forward(X_t[i : i + 1], z).squeeze(0)
            w = beta[: self.feature_dim]
            b = beta[self.feature_dim]
            probs.append(torch.sigmoid(torch.dot(w, phi) + b).item())
        return np.asarray(probs)

    @torch.no_grad()
    def predict_one(self, x: np.ndarray | torch.Tensor) -> float:
        if isinstance(x, np.ndarray):
            x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        else:
            x_t = x.to(self.device, dtype=torch.float32)
        z = self.z_mean
        beta = self.beta_mean
        phi = self.feature_model.forward(x_t.unsqueeze(0), z).squeeze(0)
        w = beta[: self.feature_dim]
        b = beta[self.feature_dim]
        return torch.sigmoid(torch.dot(w, phi) + b).item()

    def update_one(self, x: np.ndarray | torch.Tensor, y: int | float) -> float:
        if isinstance(x, np.ndarray):
            x_t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        else:
            x_t = x.to(self.device, dtype=torch.float32)
        y_t = float(y)

        # Tiny process noise to avoid covariance collapse.
        self.state_cov = self.state_cov + self.process_noise * torch.eye(
            self.state_dim, device=self.device
        )

        p, J = self._predict_prob_with_grad(x_t)
        # Bernoulli variance used as an observation-noise proxy.
        R = (p * (1.0 - p) + self.jitter).reshape(1, 1)
        J_col = J.reshape(-1, 1)
        P = self.state_cov

        S = J_col.T @ P @ J_col + R
        S = S + self.jitter * torch.eye(1, device=self.device)
        K = P @ J_col @ torch.inverse(S)
        innovation = torch.tensor([[y_t - p.item()]], device=self.device)

        self.state_mean = self.state_mean + (K @ innovation).squeeze(-1)
        self.state_cov = P - K @ S @ K.T
        self.state_cov = 0.5 * (self.state_cov + self.state_cov.T)
        self.state_cov = self.state_cov + self.jitter * torch.eye(
            self.state_dim, device=self.device
        )
        return p.item()


# =========================
# Warmup phase
# =========================


def train_warmup_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_dim: int,
    hidden_dims: Sequence[int] = (64, 32),
    feature_dim: int = 16,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    iterate_store_every: int = 10,
    iterate_skip: int = 30,
    subspace_dim: int = 10,
    hidden_prior_scale: float = 1.0,
    beta_prior_scale: float = 1.0,
    device: str = "cpu",
) -> Tuple[FullMLPClassifier, WarmupState]:
    device_t = torch.device(device)
    model = FullMLPClassifier(input_dim, hidden_dims, feature_dim).to(device_t)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ds = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    hidden_iterates: List[torch.Tensor] = []
    step = 0

    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device_t)
            yb = yb.to(device_t)
            logits = model.forward_logits(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step >= iterate_skip and step % iterate_store_every == 0:
                hidden_iterates.append(flatten_params(model.feature_extractor).cpu().clone())
            step += 1

    if len(hidden_iterates) < max(2, subspace_dim):
        raise ValueError(
            "Not enough stored SGD iterates to estimate subspace. "
            "Increase epochs or reduce iterate_skip/store_every/subspace_dim."
        )

    theta_last = flatten_params(model.feature_extractor).cpu()
    beta_last_linear = model.last.weight.detach().cpu().reshape(-1)
    beta_last_bias = model.last.bias.detach().cpu().reshape(-1)
    beta_last = torch.cat([beta_last_linear, beta_last_bias])

    H = torch.stack(hidden_iterates, dim=1)  # [m, n_iter]
    H_centered = H - theta_last.reshape(-1, 1)
    U, S, Vh = torch.linalg.svd(H_centered, full_matrices=False)
    projection = U[:, :subspace_dim].contiguous()

    hidden_mean0 = torch.zeros(subspace_dim)
    hidden_cov0 = (hidden_prior_scale ** 2) * torch.eye(subspace_dim)
    beta_mean0 = beta_last.clone()
    beta_cov0 = (beta_prior_scale ** 2) * torch.eye(beta_last.numel())

    state = WarmupState(
        offset_hidden=theta_last,
        projection=projection,
        hidden_mean0=hidden_mean0,
        hidden_cov0=hidden_cov0,
        beta_mean0=beta_mean0,
        beta_cov0=beta_cov0,
        feature_dim=feature_dim,
        hidden_param_dim=theta_last.numel(),
    )
    return model, state


# =========================
# Simple broker decision rule
# =========================


def internalise_if_below_cutoff(prob_toxic: float, cutoff: float) -> bool:
    """Inventory-free version of the paper's internalise/externalise rule."""
    return prob_toxic <= cutoff


# =========================
# Demo on synthetic data
# =========================


def make_synthetic_stream(
    n_train: int = 4000,
    n_test: int = 4000,
    d: int = 30,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthetic binary stream with mild nonlinearity + drift.
    This is only for sanity-checking the implementation.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_train + n_test, d)).astype(np.float32)

    # Nonlinear latent score with regime drift in the second half.
    score = (
        0.7 * X[:, 0]
        - 0.8 * X[:, 1]
        + 0.5 * X[:, 2] * X[:, 3]
        - 0.7 * np.sin(X[:, 4])
        + 0.25 * X[:, 5] ** 2
    )
    score[n_train:] += 0.8 * X[n_train:, 6] - 0.4 * X[n_train:, 7]
    p = 1.0 / (1.0 + np.exp(-score))
    y = rng.binomial(1, p).astype(np.float32)

    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]



def rolling_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC without sklearn dependency."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score)
    order = np.argsort(y_score)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(y_score)) + 1
    pos = y_true == 1
    n_pos = pos.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = ranks[pos].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)



def run_demo() -> None:
    set_seed(7)
    X_train, y_train, X_test, y_test = make_synthetic_stream()

    warm_model, warm_state = train_warmup_model(
        X_train=X_train,
        y_train=y_train,
        input_dim=X_train.shape[1],
        hidden_dims=(64, 32),
        feature_dim=16,
        epochs=8,
        batch_size=256,
        lr=1e-3,
        iterate_store_every=5,
        iterate_skip=20,
        subspace_dim=8,
        hidden_prior_scale=0.7,
        beta_prior_scale=0.7,
        device="cpu",
    )

    pulse = PulseBinaryClassifier(
        input_dim=X_train.shape[1],
        hidden_dims=(64, 32),
        warmup_state=warm_state,
        device="cpu",
        process_noise=1e-5,
        jitter=1e-6,
    )

    preds = []
    for x, y in zip(X_test, y_test):
        p = pulse.predict_one(x)
        preds.append(p)
        pulse.update_one(x, int(y))

    auc = rolling_auc(y_test, np.asarray(preds))
    acc = ((np.asarray(preds) >= 0.5).astype(np.float32) == y_test).mean()
    print(f"Synthetic online AUC: {auc:.4f}")
    print(f"Synthetic online ACC: {acc:.4f}")


if __name__ == "__main__":
    run_demo()
