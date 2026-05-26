"""Dataset preparation helpers for the SGD laboratory work."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .losses import add_intercept

Vec = npt.NDArray[np.floating]
Mat = npt.NDArray[np.floating]


@dataclass
class RegressionDataset:
    """Train/test split for regression experiments."""

    name: str
    X_train: Mat
    X_test: Mat
    y_train: Vec
    y_test: Vec
    X_train_no_intercept: Mat
    X_test_no_intercept: Mat
    feature_names: list[str]


def load_diabetes_dataset(test_size: float = 0.2, random_state: int = 42) -> RegressionDataset:
    """Load the real Diabetes regression dataset from scikit-learn."""

    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    diabetes = load_diabetes()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        diabetes.data,
        diabetes.target.astype(float),
        test_size=test_size,
        random_state=random_state,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    names = list(diabetes.feature_names)
    return RegressionDataset(
        name="Diabetes",
        X_train=add_intercept(X_train_scaled),
        X_test=add_intercept(X_test_scaled),
        y_train=y_train.astype(float),
        y_test=y_test.astype(float),
        X_train_no_intercept=X_train_scaled,
        X_test_no_intercept=X_test_scaled,
        feature_names=["intercept", *names],
    )


def make_polynomial_diabetes_dataset(
    n_parameters: int,
    degree: int = 4,
    test_size: float = 0.2,
    random_state: int = 42,
) -> RegressionDataset:
    """Create a polynomial Diabetes design with up to 1000 non-bias features."""

    if n_parameters < 2:
        raise ValueError("n_parameters must include intercept and at least one feature")

    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    diabetes = load_diabetes()
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        diabetes.data,
        diabetes.target.astype(float),
        test_size=test_size,
        random_state=random_state,
    )
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_raw)
    X_test_poly = poly.transform(X_test_raw)

    n_features = min(n_parameters - 1, X_train_poly.shape[1])
    X_train_poly = X_train_poly[:, :n_features]
    X_test_poly = X_test_poly[:, :n_features]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_poly)
    X_test_scaled = scaler.transform(X_test_poly)
    names = list(poly.get_feature_names_out(diabetes.feature_names))[:n_features]
    return RegressionDataset(
        name=f"Polynomial Diabetes ({n_features + 1} parameters)",
        X_train=add_intercept(X_train_scaled),
        X_test=add_intercept(X_test_scaled),
        y_train=y_train.astype(float),
        y_test=y_test.astype(float),
        X_train_no_intercept=X_train_scaled,
        X_test_no_intercept=X_test_scaled,
        feature_names=["intercept", *names],
    )
