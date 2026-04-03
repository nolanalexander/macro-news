# Environment Setup

This document describes the Python environment setup for the macro-news project using UV package manager.

## Package Manager

This project uses [UV](https://github.com/astral-sh/uv) for Python package management, which provides fast, reliable dependency resolution and virtual environment management.

## Environment Information

- **Python Version**: >=3.8
- **Virtual Environment**: `.venv/` (created by UV)
- **Lock File**: `uv.lock` (6461 lines, all dependencies locked)

## Installed Dependencies

### Core Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pandas | 3.0.2 | Data manipulation and analysis |
| numpy | 2.4.4 | Numerical computing |
| scipy | 1.17.1 | Scientific computing |
| scikit-learn | 1.8.0 | Machine learning algorithms |
| matplotlib | 3.10.8 | Data visualization |
| pyyaml | 6.0.3 | YAML configuration file parsing |
| gdelt | 0.1.14 | GDELT data access |
| tqdm | 4.67.3 | Progress bars for loops |

### Development Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| pytest | 9.0.2 | Testing framework |
| ipython | 9.12.0 | Enhanced interactive Python shell |
| jupyter | 1.1.1 | Jupyter notebook support |

## Usage

### Activating the Environment

UV automatically manages the virtual environment. To run Python scripts:

```bash
uv run python pysrc/your_script.py
```

### Installing/Updating Dependencies

To install or update dependencies after modifying `pyproject.toml`:

```bash
uv sync
```

### Adding New Dependencies

Edit `pyproject.toml` and add the package to the `dependencies` list:

```toml
dependencies = [
    "new-package>=1.0.0",
]
```

Then run:

```bash
uv sync
```

### Running Scripts

All scripts in `pysrc/` can be run using:

```bash
uv run python pysrc/script_name.py
```

Examples:
```bash
uv run python pysrc/process_price_data.py
uv run python pysrc/create_holiday_indicators.py
```

## Project Structure

The project uses `pysrc/` as the main source directory (configured in `pyproject.toml`):

```toml
[tool.hatch.build.targets.wheel]
packages = ["pysrc"]
```

## Verification

To verify all imports work correctly:

```bash
uv run python -c "import pandas; import numpy; import yaml; import scipy; from sklearn.linear_model import LinearRegression; import gdelt.base; import tqdm; import matplotlib.pyplot; print('All imports successful!')"
```

## Total Installed Packages

117 packages installed (including all dependencies and sub-dependencies)

## Notes

- The `dependency-groups` format is used instead of deprecated `tool.uv.dev-dependencies`
- All dependencies are locked in `uv.lock` for reproducible builds
- The environment uses Python 3.13.5 from anaconda3

---
*Last updated: 2026-04-02*
