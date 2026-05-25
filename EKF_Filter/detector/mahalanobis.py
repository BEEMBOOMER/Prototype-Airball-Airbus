"""Mahalanobis innovation residual detector.

This module is used inside the EKF update step.
It also provides a standalone function so the detector
interface is already clear.
"""

from __future__ import annotations

import numpy as np


def mahalanobis_distance(residual: np.ndarray, covariance: np.ndarray) -> float:
    """Return sqrt(residual.T @ inv(covariance) @ residual).

    Parameters
    ----------
    residual:
        Innovation residual vector, usually z - h(x).
    covariance:
        Innovation covariance matrix S.

    Notes
    -----
    np.linalg.solve is used instead of explicitly inverting the matrix.
    This is numerically cleaner and is the preferred implementation style.
    """
    residual = np.asarray(residual, dtype=float).reshape(-1, 1)
    covariance = np.asarray(covariance, dtype=float)

    if covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    if covariance.shape[0] != residual.shape[0]:
        raise ValueError("residual and covariance dimensions do not match")

    solved = np.linalg.solve(covariance, residual)
    distance_squared = float(residual.T @ solved)
    return float(np.sqrt(max(distance_squared, 0.0)))


def is_spoofing(distance: float, threshold: float = 3.0) -> bool:
    """Return True if the innovation distance exceeds the threshold."""
    return distance > threshold
