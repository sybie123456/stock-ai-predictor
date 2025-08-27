# stock_ai_predictor (fixed)

This is a cleaned package structure for your project, with a proper Python package and a simple CLI.

## Layout
```
stock_ai_predictor_fixed/
├─ src/
│  └─ stock_ai_predictor/
│     ├─ __init__.py
│     ├─ cli.py
│     ├─ config/
│     ├─ data/
│     ├─ features/
│     ├─ models/
│     └─ utils/
├─ scripts/
│  └─ run.py
├─ requirements-min.txt
└─ requirements-full.txt
```

## Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-min.txt
```

To include deep learning extras:
```bash
pip install -r requirements-full.txt
```

## Run
From the project root:
```bash
python -m stock_ai_predictor --symbol AAPL
# or
python scripts/run.py --symbol AAPL
```


### Alternative: install in editable mode
```bash
pip install -e .
python -m stock_ai_predictor --symbol AAPL
```
