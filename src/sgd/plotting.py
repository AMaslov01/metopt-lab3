"""Plotting helpers for SGD experiments."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from .sgd import OptimizationResult

Vec = npt.NDArray[np.floating]


def plot_loss_curves(
    results: dict[str, OptimizationResult],
    ax: Axes | None = None,
    title: str = "Convergence",
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for name, result in results.items():
        history = np.asarray(result.loss_history, dtype=float)
        ax.semilogy(np.maximum(history, 1e-12), label=name)
    ax.set_xlabel("recorded epoch")
    ax.set_ylabel("MSE objective")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    return ax


def plot_metric_by_batch(rows, metric: str = "test_RMSE", ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    batch = [row["batch_size"] for row in rows]
    values = [row[metric] for row in rows]
    ax.plot(batch, values, "o-")
    ax.set_xscale("log")
    ax.set_xlabel("batch size")
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} vs batch size")
    ax.grid(True, which="both", alpha=0.3)
    return ax


def plot_contour_slice(
    loss_fn,
    X,
    y,
    w_ref: Vec,
    idx: tuple[int, int] = (1, 2),
    span: float = 80.0,
    levels: int = 35,
    grid_n: int = 160,
    ax: Axes | None = None,
    title: str = "Loss slice",
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    i, j = idx
    xs = np.linspace(w_ref[i] - span, w_ref[i] + span, grid_n)
    ys = np.linspace(w_ref[j] - span, w_ref[j] + span, grid_n)
    Z = np.empty((grid_n, grid_n))
    for row, yv in enumerate(ys):
        for col, xv in enumerate(xs):
            w = w_ref.copy()
            w[i] = xv
            w[j] = yv
            Z[row, col] = loss_fn(w, X, y)
    Xg, Yg = np.meshgrid(xs, ys)
    ax.contourf(Xg, Yg, Z, levels=levels, cmap="viridis", alpha=0.35)
    ax.contour(Xg, Yg, Z, levels=levels, cmap="viridis", alpha=0.8)
    ax.set_xlabel(f"$w_{i}$")
    ax.set_ylabel(f"$w_{j}$")
    ax.set_title(title)
    return ax


def overlay_trajectories(
    results: dict[str, OptimizationResult],
    idx: tuple[int, int] = (1, 2),
    ax: Axes | None = None,
) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    i, j = idx
    for k, (name, result) in enumerate(results.items()):
        traj = np.asarray(result.trajectory)
        ax.plot(
            traj[:, i],
            traj[:, j],
            "o-",
            color=palette[k % len(palette)],
            markersize=2.5,
            linewidth=0.9,
            label=name,
        )
    ax.legend(fontsize=8)
    return ax


def plot_epsilon_errors(rows, ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    eps = [row["epsilon"] for row in rows]
    err = [row["relative_error"] for row in rows]
    ax.loglog(eps, err, "o-")
    ax.set_xlabel("$\\epsilon$")
    ax.set_ylabel("relative gradient error")
    ax.set_title("Finite-difference accuracy")
    ax.grid(True, which="both", alpha=0.3)
    return ax


def plot_timing(rows, ax: Axes | None = None) -> Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    methods = sorted({row["method"] for row in rows})
    for method in methods:
        subset = [row for row in rows if row["method"] == method]
        ax.plot([row["d"] for row in subset], [row["time_sec"] for row in subset], "o-", label=method)
    ax.set_xlabel("number of parameters d")
    ax.set_ylabel("time, sec")
    ax.set_title("Gradient-computation time")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return ax
