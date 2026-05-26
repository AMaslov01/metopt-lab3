"""Mini-batch SGD and common first-order modifications.

The implementation is intentionally NumPy-first: the optimizer only needs a
loss function, a gradient function, an initial point, and a design matrix with
targets.  This keeps the lab code transparent while still matching the public
hyper-parameters exposed by practical optimizers such as torch.optim and Keras.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
import tracemalloc
from typing import Callable

import numpy as np
import numpy.typing as npt

from .lr_schedules import make_lr_schedule

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]
LossFn = Callable[[Vec, Mat, Vec], float]
GradFn = Callable[[Vec, Mat, Vec], Vec]


@dataclass
class SGDConfig:
    """Hyper-parameters for SGD-like optimizers.

    Parameters mirror the names used by deep-learning libraries where possible.
    ``optimizer`` can be one of ``sgd``, ``momentum``, ``nesterov``,
    ``adagrad``, ``rmsprop``, ``adam`` or ``adamw``.
    """

    optimizer: str = "sgd"
    lr: float = 1e-2
    batch_size: int | None = 32
    max_epochs: int = 300
    tol: float = 1e-8
    shuffle: bool = True
    random_state: int = 42
    lr_schedule: str = "constant"
    decay: float = 1e-3
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    rho: float = 0.9
    epsilon: float = 1e-8
    weight_decay: float = 0.0
    regularize_intercept: bool = False
    record_every: int = 1

    def as_dict(self) -> dict[str, float | int | bool | str | None]:
        return asdict(self)


@dataclass
class OptimizationResult:
    """Container for a single stochastic-optimization run."""

    weights: Vec
    loss_value: float
    n_epochs: int
    n_steps: int
    n_loss_evals: int
    n_grad_evals: int
    trajectory: list[Vec] = field(default_factory=list)
    loss_history: list[float] = field(default_factory=list)
    lr_history: list[float] = field(default_factory=list)
    converged: bool = False
    message: str = "max_epochs reached"
    elapsed_time: float = 0.0
    peak_memory_bytes: int = 0
    arithmetic_ops: int = 0
    config: SGDConfig | None = None


class SGD:
    """Configurable mini-batch optimizer with SGD modifications."""

    SUPPORTED = {"sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw"}

    def __init__(self, config: SGDConfig | None = None, **kwargs) -> None:
        self.config = config if config is not None else SGDConfig(**kwargs)
        if self.config.optimizer not in self.SUPPORTED:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer!r}")

    def minimize(
        self,
        loss_fn: LossFn,
        grad_fn: GradFn,
        x0: Vec | list[float],
        X: Mat,
        y: Vec,
    ) -> OptimizationResult:
        """Minimize ``loss_fn`` using stochastic gradients from ``grad_fn``."""

        cfg = self.config
        w: Vec = np.array(x0, dtype=float)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        batch_size = n_samples if cfg.batch_size is None else min(int(cfg.batch_size), n_samples)
        batch_size = max(batch_size, 1)

        lr_at = make_lr_schedule(cfg.lr_schedule, lr0=cfg.lr, decay=cfg.decay)
        rng = np.random.default_rng(cfg.random_state)

        velocity = np.zeros_like(w)
        grad_sq_sum = np.zeros_like(w)
        avg_sq_grad = np.zeros_like(w)
        m = np.zeros_like(w)
        v = np.zeros_like(w)

        loss_history: list[float] = []
        trajectory: list[Vec] = []
        lr_history: list[float] = []
        n_steps = 0
        n_loss_evals = 0
        n_grad_evals = 0
        converged = False
        message = "max_epochs reached"

        tracemalloc.start()
        start = time.perf_counter()
        try:
            prev_loss = float(loss_fn(w, X, y))
            n_loss_evals += 1
            loss_history.append(prev_loss)
            trajectory.append(w.copy())

            for epoch in range(cfg.max_epochs):
                order = rng.permutation(n_samples) if cfg.shuffle else np.arange(n_samples)
                for start_idx in range(0, n_samples, batch_size):
                    batch_idx = order[start_idx:start_idx + batch_size]
                    X_batch = X[batch_idx]
                    y_batch = y[batch_idx]
                    grad = grad_fn(w, X_batch, y_batch)
                    n_grad_evals += 1
                    n_steps += 1
                    lr = lr_at(n_steps)
                    lr_history.append(lr)
                    w = self._step(w, grad, lr, n_steps, velocity, grad_sq_sum, avg_sq_grad, m, v)

                if (epoch + 1) % cfg.record_every != 0:
                    continue

                current_loss = float(loss_fn(w, X, y))
                n_loss_evals += 1
                loss_history.append(current_loss)
                trajectory.append(w.copy())

                if abs(prev_loss - current_loss) <= cfg.tol * max(1.0, abs(prev_loss)):
                    converged = True
                    message = "|delta loss| <= tol"
                    break
                prev_loss = current_loss

            final_loss = float(loss_fn(w, X, y))
            n_loss_evals += 1
            if not loss_history or final_loss != loss_history[-1]:
                loss_history.append(final_loss)
                trajectory.append(w.copy())
        finally:
            elapsed = time.perf_counter() - start
            _, peak_memory = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        ops = estimate_linear_regression_ops(n_steps, batch_size, n_features)
        return OptimizationResult(
            weights=w,
            loss_value=final_loss,
            n_epochs=epoch + 1 if "epoch" in locals() else 0,
            n_steps=n_steps,
            n_loss_evals=n_loss_evals,
            n_grad_evals=n_grad_evals,
            trajectory=trajectory,
            loss_history=loss_history,
            lr_history=lr_history,
            converged=converged,
            message=message,
            elapsed_time=elapsed,
            peak_memory_bytes=peak_memory,
            arithmetic_ops=ops,
            config=cfg,
        )

    def _step(
        self,
        w: Vec,
        grad: Vec,
        lr: float,
        step: int,
        velocity: Vec,
        grad_sq_sum: Vec,
        avg_sq_grad: Vec,
        m: Vec,
        v: Vec,
    ) -> Vec:
        cfg = self.config
        opt = cfg.optimizer

        if opt == "sgd":
            return w - lr * grad

        if opt == "momentum":
            velocity *= cfg.momentum
            velocity -= lr * grad
            return w + velocity

        if opt == "nesterov":
            previous_velocity = velocity.copy()
            velocity *= cfg.momentum
            velocity -= lr * grad
            return w - cfg.momentum * previous_velocity + (1.0 + cfg.momentum) * velocity

        if opt == "adagrad":
            grad_sq_sum += grad * grad
            return w - lr * grad / (np.sqrt(grad_sq_sum) + cfg.epsilon)

        if opt == "rmsprop":
            avg_sq_grad *= cfg.rho
            avg_sq_grad += (1.0 - cfg.rho) * grad * grad
            return w - lr * grad / (np.sqrt(avg_sq_grad) + cfg.epsilon)

        if opt in {"adam", "adamw"}:
            m *= cfg.beta1
            m += (1.0 - cfg.beta1) * grad
            v *= cfg.beta2
            v += (1.0 - cfg.beta2) * grad * grad
            m_hat = m / (1.0 - cfg.beta1 ** step)
            v_hat = v / (1.0 - cfg.beta2 ** step)
            if opt == "adamw" and cfg.weight_decay > 0.0:
                mask = np.ones_like(w)
                if not cfg.regularize_intercept:
                    mask[0] = 0.0
                w = w - lr * cfg.weight_decay * mask * w
            return w - lr * m_hat / (np.sqrt(v_hat) + cfg.epsilon)

        raise RuntimeError(f"Unsupported optimizer: {opt!r}")


def estimate_linear_regression_ops(n_steps: int, batch_size: int, n_features: int) -> int:
    """Rough arithmetic-operation count for MSE gradient updates.

    Per mini-batch we count matrix-vector prediction, residual construction,
    matrix-vector gradient, and a vector update.  The value is approximate but
    consistent across methods, which is what the comparative table needs.
    """

    per_step = 4 * batch_size * n_features + 6 * n_features
    return int(n_steps * per_step)
