# Contributing to BikeShare Demand Planner

Thank you for your interest in improving **BikeShare Demand Planner**. This guide outlines the development workflow, technical standards, and validation checks expected for contributions.

---

## Getting Started

1. Fork the repository and create a branch from `main`:
   ```bash
   git checkout -b docs/your-topic
   ```
2. Set up a Python 3.12 virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS / Linux:      source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app locally to verify everything works:
   ```bash
   streamlit run application/app.py
   ```

See [docs/SETUP.md](docs/SETUP.md) for optional dependencies (`statsmodels`, `matplotlib`) and Git LFS notes for `models/best_sarima_model.pkl`.

---

## Project Standards

- **Verify Metrics & Behavior:** Never state model metrics, features, or pipeline behaviors in documentation without verifying them directly against the codebase, serialized models, or CSV artifacts in `results/` and `predictions/`.
- **Preserve Leakage Safety:** Any time-series feature changes must compute lags by exact timestamps and restrict rolling windows strictly to `history.index < timestamp`.
- **Keep Operational Artifacts Untracked:** Never commit `.venv/`, `.env`, `data/planner.db`, or temporary logs.
- **Documentation Integrity:** Update relevant files in `docs/` and `README.md` whenever architecture, features, or setup instructions change.

---

## Commit & Pull Request Guidelines

- Use clear [Conventional Commits](https://www.conventionalcommits.org/) prefixes (`docs:`, `feat:`, `fix:`, `chore:`, `ci:`, `test:`).
- Keep commits focused on logically related changes.
- Before opening a pull request, run the repository validation checks:
  ```bash
  python -m py_compile application/app.py application/utils/forecasting.py application/utils/planner_services.py application/utils/ui_theme.py
  ```
- Complete all applicable sections in [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md).
