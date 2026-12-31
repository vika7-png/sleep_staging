"""Score subjects 0-19, the subset other studies use. Run: python -m src.benchmark

Fifteen of these people were used to choose features and settings, so this is a
check that the pipeline is in a sensible range, not an unbiased result.
"""
import json

import numpy as np

import config
from src.train import MODELS, STAGES, train_all
from src.triage import METRICS_PATH, f1_summary

if __name__ == "__main__":
    metrics = json.loads(METRICS_PATH.read_text())
    metrics["benchmark"] = {}
    for name in MODELS:
        data = train_all(name, [config.BENCHMARK_SUBJECTS], weightings=(False,), inner=False)
        y = np.array([STAGES.index(s) for s in data["stage"]])
        metrics["benchmark"][name] = f1_summary(y, data["plain_outer"].argmax(1))
        print(f"{name}: macro F1 {metrics['benchmark'][name]['macro_f1']:.3f}")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
