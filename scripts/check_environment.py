"""Check the core Python stack and optional tools without downloading data."""

from importlib import import_module, metadata
from pathlib import Path
import shutil
import subprocess
import sys


PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn.linear_model",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "lime": "lime.lime_text",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "streamlit": "streamlit",
    "requests": "requests",
    "pytest": "pytest",
    "httpx": "httpx",
}


def check_tool(*command: str) -> bool:
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=15, check=True
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"[WARN] {' '.join(command)}: {error}")
        return False
    print(f"[OK] {result.stdout.strip()}")
    return True


def main() -> int:
    print(f"Python {sys.version.split()[0]} ({Path(sys.prefix).name})")
    if sys.prefix == sys.base_prefix:
        print("[WARN] Use the project virtual environment.")
    failures = []
    for package, module in PACKAGES.items():
        try:
            import_module(module)
            if package == "scikit-learn":
                for part in ("ensemble", "feature_extraction.text", "naive_bayes"):
                    import_module(f"sklearn.{part}")
            print(f"[OK] {package} {metadata.version(package)}")
        except Exception as error:
            failures.append(package)
            print(f"[FAIL] {package}: {error}")
    check_tool("git", "--version")
    if shutil.which("docker"):
        check_tool("docker", "compose", "version")
        check_tool("docker", "info", "--format", "Docker Engine {{.ServerVersion}}")
    else:
        print("[WARN] Docker CLI missing. Required for container deployment.")
    if failures:
        print("Failed imports:", ", ".join(failures))
        return 1
    print("Python imports passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
