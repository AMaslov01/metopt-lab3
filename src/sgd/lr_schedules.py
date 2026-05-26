"""Learning-rate schedules used by the custom SGD implementation."""

from __future__ import annotations

from typing import Callable


LRSchedule = Callable[[int], float]


def make_lr_schedule(name: str, lr0: float, decay: float = 1e-3) -> LRSchedule:
    """Return a schedule ``step -> learning_rate``."""

    if lr0 <= 0:
        raise ValueError("lr0 must be positive")
    if decay < 0:
        raise ValueError("decay must be non-negative")

    if name == "constant":
        return lambda step: float(lr0)
    if name == "inverse_time":
        return lambda step: float(lr0 / (1.0 + decay * max(step - 1, 0)))
    if name == "sqrt_decay":
        return lambda step: float(lr0 / (1.0 + decay * max(step - 1, 0)) ** 0.5)
    if name == "exponential":
        return lambda step: float(lr0 * (1.0 - decay) ** max(step - 1, 0))

    raise ValueError(
        "Unknown learning-rate schedule. "
        "Expected one of: constant, inverse_time, sqrt_decay, exponential."
    )


SCHEDULES = ("constant", "inverse_time", "sqrt_decay", "exponential")
