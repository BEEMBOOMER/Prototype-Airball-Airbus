# EKF Filter

This package contains the EKF and spoof-detection components used by the AirBall dashboard.

## Contents

- `ekf/` contains the dashboard adapter and EKF implementation.
- `detector/` contains the Mahalanobis-based detection helpers.
- `scripts/verify_environment.py` runs a lightweight import check.
- `tests/` contains a small optional smoke test for the scaffold module.

## Quick check

```bash
python EKF_Filter/scripts/verify_environment.py
```

## Optional scaffold run

```bash
python EKF_Filter/ekf/ekf_scaffold.py
```

The scaffold is a standalone sanity check for the EKF math and detector flow. It is not required to run the main dashboard.
