"""
Stage 1 environment verification script.

Run this script to confirm Python and all required Data Science libraries
are installed and working properly inside the virtual environment.
"""

import importlib
import sys

from src.config import PROJECT_ROOT, RAW_DATA_DIR

REQUIRED_PACKAGES = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("scikit-learn", "sklearn"),
    ("jupyter", "jupyter"),
    ("ipykernel", "ipykernel"),
    ("streamlit", "streamlit"),
    ("joblib", "joblib"),
]


def main() -> None:
    """Check Python version, project root, and required library imports."""
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Python executable: {sys.executable}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Raw data folder: {RAW_DATA_DIR}")
    print("-" * 50)

    all_ok = True
    for display_name, import_name in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "installed")
            print(f"[OK] {display_name:<15} -> {version}")
        except ImportError as exc:
            all_ok = False
            print(f"[FAIL] {display_name:<15} -> {exc}")

    print("-" * 50)
    if all_ok:
        print("Environment check passed! Ready for Stage 2.")
    else:
        print("Some libraries failed to import. Check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
