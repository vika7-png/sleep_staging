"""Rebuild every number and chart. Run: python -m src.run_all"""
import subprocess
import sys

STEPS = [
    "download", "plot_stages", "features", "context", "train",
    "triage", "errors", "benchmark", "report",
]

if __name__ == "__main__":
    for step in STEPS:
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, "-m", f"src.{step}"], check=True)
