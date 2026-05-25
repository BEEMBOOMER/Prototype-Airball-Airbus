"""Basic smoke test for the EKF scaffold.

Run:
    python -m pytest tests

pytest is not included in requirements.txt by default. Install it only if you
want formal tests:
    pip install pytest
"""

from ekf.ekf_scaffold import run_smoke_test


def test_scaffold_runs_100_steps():
    summary = run_smoke_test(num_steps=100, seed=1)
    assert summary["timesteps"] == 100.0
    assert "max_mahalanobis_distance" in summary
