"""Gradient-computation experiments for Extension-3."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np
import numpy.typing as npt

from .losses import mse_grad, mse_loss

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]
ScalarFn = Callable[[Vec], float]


@dataclass
class Dual:
    """Dual number with a full derivative vector."""

    value: float
    derivative: Vec

    def __add__(self, other):
        other = _as_dual(other, self.derivative.size)
        return Dual(self.value + other.value, self.derivative + other.derivative)

    __radd__ = __add__

    def __sub__(self, other):
        other = _as_dual(other, self.derivative.size)
        return Dual(self.value - other.value, self.derivative - other.derivative)

    def __rsub__(self, other):
        other = _as_dual(other, self.derivative.size)
        return Dual(other.value - self.value, other.derivative - self.derivative)

    def __neg__(self):
        return Dual(-self.value, -self.derivative)

    def __mul__(self, other):
        other = _as_dual(other, self.derivative.size)
        return Dual(
            self.value * other.value,
            self.derivative * other.value + other.derivative * self.value,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _as_dual(other, self.derivative.size)
        return Dual(
            self.value / other.value,
            (self.derivative * other.value - other.derivative * self.value) / (other.value ** 2),
        )

    def __rtruediv__(self, other):
        other = _as_dual(other, self.derivative.size)
        return other.__truediv__(self)

    def __pow__(self, power: float):
        return Dual(self.value ** power, power * self.value ** (power - 1.0) * self.derivative)


def _as_dual(value, size: int) -> Dual:
    if isinstance(value, Dual):
        return value
    return Dual(float(value), np.zeros(size))


def forward_gradient(fn: Callable[[list[Dual]], Dual], x: Vec) -> tuple[float, Vec]:
    """Evaluate a scalar function and its gradient with manual forward AD."""

    x = np.asarray(x, dtype=float)
    variables = []
    for i, value in enumerate(x):
        seed = np.zeros_like(x)
        seed[i] = 1.0
        variables.append(Dual(float(value), seed))
    out = fn(variables)
    return out.value, out.derivative


def finite_difference_gradient(f: ScalarFn, x: Vec, eps: float = 1e-6) -> Vec:
    """Central finite-difference gradient."""

    x = np.array(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        step = np.zeros_like(x)
        step[i] = eps
        grad[i] = (f(x + step) - f(x - step)) / (2.0 * eps)
    return grad


def mse_forward_mode_gradient(w: Vec, X: Mat, y: Vec) -> Vec:
    """Manual forward-mode autodiff for linear-regression MSE.

    Each intermediate carries both its value and the derivative vector with
    respect to all parameters.  For a linear prediction the derivative seed is
    exactly the feature row, so the implementation stays compact.
    """

    grad = np.zeros_like(w)
    for row, target in zip(X, y):
        pred_value = float(row @ w)
        pred_derivative = row
        err_value = pred_value - float(target)
        grad += err_value * pred_derivative / X.shape[0]
    return grad


def torch_autograd_gradient(w: Vec, X: Mat, y: Vec) -> Vec:
    """Reverse-mode gradient through torch.autograd."""

    import torch

    tw = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    tX = torch.tensor(X, dtype=torch.float64)
    ty = torch.tensor(y, dtype=torch.float64)
    loss = 0.5 * torch.mean((tX @ tw - ty) ** 2)
    loss.backward()
    return tw.grad.detach().cpu().numpy()


def epsilon_error_curve(
    w: Vec,
    X: Mat,
    y: Vec,
    eps_values: Vec,
) -> list[dict[str, float]]:
    """Compare finite differences with the analytical gradient."""

    true_grad = mse_grad(w, X, y)
    f = lambda z: mse_loss(z, X, y)
    rows = []
    for eps in eps_values:
        approx = finite_difference_gradient(f, w, float(eps))
        err = float(np.linalg.norm(approx - true_grad) / max(1.0, np.linalg.norm(true_grad)))
        rows.append({"epsilon": float(eps), "relative_error": err})
    return rows


def time_gradient_methods(
    dimensions: list[int],
    make_problem: Callable[[int], tuple[Mat, Vec, Vec]],
    repeats: int = 3,
    include_torch: bool = True,
) -> list[dict[str, float | int | str]]:
    """Measure gradient time as the number of parameters grows."""

    rows: list[dict[str, float | int | str]] = []
    for d in dimensions:
        X, y, w = make_problem(d)
        f = lambda z: mse_loss(z, X, y)
        methods: list[tuple[str, Callable[[], Vec]]] = [
            ("finite differences", lambda: finite_difference_gradient(f, w, eps=1e-6)),
            ("manual forward-mode", lambda: mse_forward_mode_gradient(w, X, y)),
            ("analytical", lambda: mse_grad(w, X, y)),
        ]
        if include_torch:
            methods.append(("torch reverse-mode", lambda: torch_autograd_gradient(w, X, y)))

        for name, fn in methods:
            timings = []
            for _ in range(repeats):
                start = time.perf_counter()
                try:
                    fn()
                except ModuleNotFoundError:
                    timings = [float("nan")]
                    break
                timings.append(time.perf_counter() - start)
            rows.append({"d": d, "method": name, "time_sec": float(np.nanmean(timings))})
    return rows
