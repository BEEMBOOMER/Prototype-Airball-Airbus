# Surrogate Model

This folder contains the local surrogate-model code and saved artifacts used by the dashboard EKF pipeline.

## Contents

- `predict.py` loads the trained model for runtime inference.
- `model.py` defines the network structure.
- `prepare_data.py`, `train_surrogate.py`, and evaluation scripts are for offline training and analysis.
- `artifacts/` stores the saved model and scalers required at runtime.

## Notes

- The dashboard uses these files locally and does not depend on any cloud service.
- Training outputs generated during experiments should be written to ignored `results/` paths rather than committed.
