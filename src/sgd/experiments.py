"""Experiment runners and summary utilities for the notebook."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import time
import tracemalloc

import numpy as np
import numpy.typing as npt

from .data import RegressionDataset
from .losses import (
    Regularization,
    make_mse_grad,
    make_mse_loss,
    regression_metrics,
)
from .sgd import SGD, SGDConfig, OptimizationResult, estimate_linear_regression_ops

Vec = npt.NDArray[np.floating]


def evaluate_weights(result: OptimizationResult, dataset: RegressionDataset) -> dict[str, float]:
    train_pred = dataset.X_train @ result.weights
    test_pred = dataset.X_test @ result.weights
    train_metrics = regression_metrics(dataset.y_train, train_pred)
    test_metrics = regression_metrics(dataset.y_test, test_pred)
    return {
        "train_loss": result.loss_value,
        "train_RMSE": train_metrics["RMSE"],
        "test_RMSE": test_metrics["RMSE"],
        "test_MAE": test_metrics["MAE"],
        "test_R2": test_metrics["R2"],
    }


def result_row(name: str, result: OptimizationResult, dataset: RegressionDataset) -> dict[str, float | int | str | bool]:
    metrics = evaluate_weights(result, dataset)
    cfg = result.config or SGDConfig()
    return {
        "method": name,
        "batch_size": cfg.batch_size if cfg.batch_size is not None else dataset.X_train.shape[0],
        "lr": cfg.lr,
        "schedule": cfg.lr_schedule,
        "epochs": result.n_epochs,
        "steps": result.n_steps,
        "converged": result.converged,
        "loss": result.loss_value,
        "test_RMSE": metrics["test_RMSE"],
        "test_MAE": metrics["test_MAE"],
        "test_R2": metrics["test_R2"],
        "time_sec": result.elapsed_time,
        "peak_memory_kb": result.peak_memory_bytes / 1024,
        "ops_estimate": result.arithmetic_ops,
    }


def run_custom_methods(
    dataset: RegressionDataset,
    configs: dict[str, SGDConfig],
    reg: Regularization | None = None,
    w0: Vec | None = None,
) -> tuple[dict[str, OptimizationResult], list[dict[str, float | int | str | bool]]]:
    """Run several custom optimizers and return results plus table rows."""

    loss_fn = make_mse_loss(reg)
    grad_fn = make_mse_grad(reg)
    initial = np.zeros(dataset.X_train.shape[1]) if w0 is None else np.array(w0, dtype=float)
    results: dict[str, OptimizationResult] = {}
    rows: list[dict[str, float | int | str | bool]] = []
    for name, cfg in configs.items():
        run = SGD(cfg).minimize(loss_fn, grad_fn, initial, dataset.X_train, dataset.y_train)
        results[name] = run
        rows.append(result_row(name, run, dataset))
    return results, rows


def batch_size_configs(
    batch_sizes: Iterable[int],
    base: SGDConfig,
    optimizer: str = "sgd",
) -> dict[str, SGDConfig]:
    return {
        f"batch={batch_size}": replace(base, optimizer=optimizer, batch_size=batch_size)
        for batch_size in batch_sizes
    }


def run_regularization_grid(
    dataset: RegressionDataset,
    base_config: SGDConfig,
    regularizers: dict[str, Regularization | None],
) -> tuple[dict[str, OptimizationResult], list[dict[str, float | int | str | bool]]]:
    results: dict[str, OptimizationResult] = {}
    rows: list[dict[str, float | int | str | bool]] = []
    for name, reg in regularizers.items():
        run_results, run_rows = run_custom_methods(dataset, {name: base_config}, reg=reg)
        results[name] = run_results[name]
        rows.extend(run_rows)
    return results, rows


def run_torch_optimizer(
    dataset: RegressionDataset,
    optimizer_name: str,
    lr: float = 1e-2,
    batch_size: int = 32,
    max_epochs: int = 300,
    random_state: int = 42,
    **optimizer_kwargs,
) -> tuple[OptimizationResult, dict[str, float | int | str | bool]]:
    """Run a torch.optim optimizer on the same linear-regression objective."""

    import torch

    torch.manual_seed(random_state)
    X = torch.tensor(dataset.X_train, dtype=torch.float64)
    y = torch.tensor(dataset.y_train, dtype=torch.float64)
    w = torch.zeros(dataset.X_train.shape[1], dtype=torch.float64, requires_grad=True)
    opt_cls = getattr(torch.optim, optimizer_name)
    opt = opt_cls([w], lr=lr, **optimizer_kwargs)
    rng = np.random.default_rng(random_state)
    n_samples, n_features = dataset.X_train.shape

    losses: list[float] = []
    trajectory: list[Vec] = []
    lr_history: list[float] = []
    n_steps = 0
    tracemalloc.start()
    start = time.perf_counter()
    try:
        for _epoch in range(max_epochs):
            order = rng.permutation(n_samples)
            for start_idx in range(0, n_samples, batch_size):
                idx = torch.tensor(order[start_idx:start_idx + batch_size], dtype=torch.long)
                opt.zero_grad()
                residual = X[idx] @ w - y[idx]
                loss = 0.5 * torch.mean(residual * residual)
                loss.backward()
                opt.step()
                n_steps += 1
                lr_history.append(float(opt.param_groups[0]["lr"]))
            with torch.no_grad():
                full_residual = X @ w - y
                losses.append(float(0.5 * torch.mean(full_residual * full_residual)))
                trajectory.append(w.detach().cpu().numpy().copy())
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    weights = w.detach().cpu().numpy().copy()
    result = OptimizationResult(
        weights=weights,
        loss_value=losses[-1],
        n_epochs=max_epochs,
        n_steps=n_steps,
        n_loss_evals=max_epochs,
        n_grad_evals=n_steps,
        trajectory=trajectory,
        loss_history=losses,
        lr_history=lr_history,
        converged=False,
        message="fixed epoch budget",
        elapsed_time=elapsed,
        peak_memory_bytes=peak,
        arithmetic_ops=estimate_linear_regression_ops(n_steps, batch_size, n_features),
        config=SGDConfig(optimizer=optimizer_name.lower(), lr=lr, batch_size=batch_size, max_epochs=max_epochs),
    )
    return result, result_row(f"torch.{optimizer_name}", result, dataset)


def run_catboost_regression(
    dataset: RegressionDataset,
    iterations: int = 400,
    depth: int = 3,
    learning_rate: float = 0.03,
    random_seed: int = 42,
) -> dict[str, float | int | str]:
    """Train CatBoostRegressor and return the same external metrics."""

    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        random_seed=random_seed,
        verbose=False,
    )
    start = time.perf_counter()
    model.fit(dataset.X_train_no_intercept, dataset.y_train)
    elapsed = time.perf_counter() - start
    pred = model.predict(dataset.X_test_no_intercept)
    metrics = regression_metrics(dataset.y_test, pred)
    return {
        "method": "CatBoostRegressor",
        "iterations": iterations,
        "depth": depth,
        "learning_rate": learning_rate,
        "test_RMSE": metrics["RMSE"],
        "test_MAE": metrics["MAE"],
        "test_R2": metrics["R2"],
        "time_sec": elapsed,
    }
