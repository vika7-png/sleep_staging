"""Subject IDs, seed and paths shared by the whole project."""
from pathlib import Path

SEED = 42

# Drawn at random (seed 42) within age group and sex.
SUBJECTS_BY_AGE_GROUP = {
    "25-34": [1, 5, 8, 11, 18],
    "50-60": [29, 30, 31, 35, 81],
    "66-74": [41, 45, 48, 51, 58],
    "85-101": [61, 65, 70, 71, 75],
}
PROJECT_SUBJECTS = [s for ids in SUBJECTS_BY_AGE_GROUP.values() for s in ids]

# Standard benchmark subset, used only to check the loader's stage counts.
BENCHMARK_SUBJECTS = list(range(20))

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CASSETTE_DIR = DATA_DIR / "sleep-cassette"
RESULTS_DIR = ROOT / "results"
