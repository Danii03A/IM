"""Reproduce the competitive analysis from the cleaned PATSTAT extracts."""
from pathlib import Path
import os
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, "1")
    scripts = (
        "sector.py",
        "landscape.py",
        "present_score.py",
        "future_score.py",
        "quadrant.py",
        "analysis.py",
    )
    for step, script in enumerate(scripts, start=1):
        print(f"Running Step {step}", flush=True)
        subprocess.run([sys.executable, root / "src" / script], env=env, check=True)


if __name__ == "__main__":
    main()
