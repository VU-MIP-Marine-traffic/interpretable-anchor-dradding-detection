import importlib
import os
import sys

# 1) Python version requirements
REQUIRED_PYTHON_MAJOR = 3
REQUIRED_PYTHON_MINOR = 9

# 2) List of core modules you expect in your env
REQUIRED_MODULES = [
    "numpy",
    "pandas",
    "matplotlib",
    "seaborn",
    "tqdm",
    "geopandas",
    "shapely",
    "folium",
    "ipykernel",
    "notebook",
    "torch",
    "click",
    "sklearn",
    "umap",
    "contextily",
    "geoplot",
    "pygame",
]

# 3) Optional modules (nice to have but not critical)
OPTIONAL_MODULES = [
    "pytest",
    "black",
    "ruff",
    "isort",
]


def check_python_version():
    if (
        sys.version_info.major != REQUIRED_PYTHON_MAJOR
        or sys.version_info.minor < REQUIRED_PYTHON_MINOR
    ):
        sys.exit(
            f"✗ Python {REQUIRED_PYTHON_MAJOR}.{REQUIRED_PYTHON_MINOR}+ required, "
            f"found {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        )
    print(
        f"✓ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} OK"
    )


def check_modules():
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
            print(f"✓ {mod} importable")
        except ImportError:
            print(f"✗ {mod} NOT found")
            missing.append(mod)
    if missing:
        sys.exit(f"Missing required packages: {', '.join(missing)}")


def check_optional_modules():
    missing = []
    for mod in OPTIONAL_MODULES:
        try:
            importlib.import_module(mod)
            print(f"✓ {mod} available")
        except ImportError:
            print(f"⚠ {mod} not found (optional)")
            missing.append(mod)
    return missing


def check_conda_env():
    env = os.environ.get("CONDA_DEFAULT_ENV")
    if env:
        print(f"✓ Running inside conda env: {env}")
    else:
        print("⚠ Not in a conda env (CONDA_DEFAULT_ENV not set)")


def check_torch_cuda():
    try:
        import torch

        if torch.cuda.is_available():
            print("✓ torch.cuda is available (GPU OK)")
        else:
            print("⚠ torch.cuda not available (CPU-only)")
    except ImportError:
        # torch import failure already caught above
        pass


def main():
    print("🔍 Testing SEAuAIS development environment...\n")

    check_python_version()
    print()

    check_modules()
    print()

    missing_optional = check_optional_modules()
    print()

    check_conda_env()
    check_torch_cuda()

    print("\n" + "=" * 50)
    if missing_optional:
        print(f"⚠ Environment setup complete! {len(missing_optional)} optional packages missing.")
        print(f"Consider installing: pip install {' '.join(missing_optional)}")
    else:
        print("✅ Development environment passes all tests!")
    print("=" * 50)


if __name__ == "__main__":
    main()
