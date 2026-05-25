# AirBall

AirBall is a GNSS anti-spoofing dashboard and filtering project built for a competition submission.

## Requirements

- Python 3.11

## Setup

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python Dashboard/app.py
```

Open `http://localhost:8050` after the app starts.

## Repository layout

- `Dashboard/` contains the Dash app and playback pipeline.
- `EKF_Filter/` contains the EKF and spoof-detection logic.
- `surrogate_model/` contains the local prediction model and artifacts.
- `Data/` and `variant2_real_irs_full_rows_for_anay/` contain bundled CSV data.
