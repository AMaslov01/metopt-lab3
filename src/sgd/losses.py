"""Loss functions, gradients, regularization and regression metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]


@dataclass
class Regularization:
    """Regularization settings for linear regression."""

    kind: str | None = None
    alpha: float = 0.0
    l1_ratio: float = 0.5
    regularize_intercept: bool = False


def add_intercept(X: Mat) -> Mat:
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(X.shape[0]), X])


def regularization_penalty(w: Vec, reg: Regularization | None) -> float:
    if reg is None or reg.kind is None or reg.alpha <= 0.0:
        return 0.0
    coeffs = _regularized_coefficients(w, reg.regularize_intercept)
    if reg.kind == "l1":
        return float(reg.alpha * np.sum(np.abs(coeffs)))
    if reg.kind == "l2":
        return float(0.5 * reg.alpha * np.dot(coeffs, coeffs))
    if reg.kind == "elasticnet":
        l1 = reg.l1_ratio * np.sum(np.abs(coeffs))
        l2 = 0.5 * (1.0 - reg.l1_ratio) * np.dot(coeffs, coeffs)
        return float(reg.alpha * (l1 + l2))
    raise ValueError(f"Unknown regularization: {reg.kind!r}")


def regularization_grad(w: Vec, reg: Regularization | None) -> Vec:
    grad = np.zeros_like(w)
    if reg is None or reg.kind is None or reg.alpha <= 0.0:
        return grad

    start = 0 if reg.regularize_intercept else 1
    coeffs = w[start:]
    if reg.kind == "l1":
        grad[start:] = reg.alpha * np.sign(coeffs)
    elif reg.kind == "l2":
        grad[start:] = reg.alpha * coeffs
    elif reg.kind == "elasticnet":
        grad[start:] = reg.alpha * (
            reg.l1_ratio * np.sign(coeffs) + (1.0 - reg.l1_ratio) * coeffs
        )
    else:
        raise ValueError(f"Unknown regularization: {reg.kind!r}")
    return grad


def mse_loss(w: Vec, X: Mat, y: Vec, reg: Regularization | None = None) -> float:
    residual = X @ w - y
    data_loss = 0.5 * float(np.mean(residual * residual))
    return data_loss + regularization_penalty(w, reg)


def mse_grad(w: Vec, X: Mat, y: Vec, reg: Regularization | None = None) -> Vec:
    residual = X @ w - y
    grad = X.T @ residual / X.shape[0]
    return grad + regularization_grad(w, reg)


def make_mse_loss(reg: Regularization | None = None):
    return lambda w, X, y: mse_loss(w, X, y, reg=reg)


def make_mse_grad(reg: Regularization | None = None):
    return lambda w, X, y: mse_grad(w, X, y, reg=reg)


def closed_form_lstsq(X: Mat, y: Vec) -> Vec:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def closed_form_ridge(X: Mat, y: Vec, alpha: float = 1e-2, regularize_intercept: bool = False) -> Vec:
    n_features = X.shape[1]
    penalty = alpha * np.eye(n_features)
    if not regularize_intercept:
        penalty[0, 0] = 0.0
    return np.linalg.solve(X.T @ X / X.shape[0] + penalty, X.T @ y / X.shape[0])


def regression_metrics(y_true: Vec, y_pred: Vec) -> dict[str, float]:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    mse = float(np.mean(err * err))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum(err * err)) / denom if denom > 0.0 else float("nan")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def _regularized_coefficients(w: Vec, regularize_intercept: bool) -> Vec:
    return w if regularize_intercept else w[1:]
