"""Show where the headline model is wrong. Run: python -m src.errors

Adds an "errors" section to results/metrics.json and draws error_analysis.png.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.train import STAGES
from src.triage import (
    HEADLINE_LIMIT, INK, METRICS_PATH, MUTED, evaluate, load_predictions, share_and_error,
)

SERIES = {"all_error": ("All segments", "#f47230"), "auto_error": ("Auto-scored", "#257de0")}


def next_to_transition(subject, night, segment, stage):
    """True where the adjacent segment before or after has a different stage."""
    change = (
        (np.diff(subject) == 0) & (np.diff(night) == 0) & (np.diff(segment) == 1)
        & (stage[1:] != stage[:-1])
    )
    return np.append(False, change) | np.append(change, False)


def breakdown(rows_by_label, correct, auto):
    """Error over all segments and over auto-scored ones, for each group of rows."""
    out = {}
    for label, rows in rows_by_label.items():
        share, auto_error = share_and_error(auto[rows], correct[rows])
        out[label] = {
            "segments": int(rows.sum()),
            "all_error": float((~correct[rows]).mean()),
            "auto_share": share,
            "auto_error": auto_error,
        }
    return out


def analyse(data, arrays):
    subject, stage = data["subject"], data["stage"]
    correct, auto, predicted = arrays["correct"], arrays["auto"], arrays["predicted"]
    near = next_to_transition(subject, data["night"], data["segment"], stage)
    ages = config.SUBJECTS_BY_AGE_GROUP
    result = {
        "stage": breakdown({s: stage == s for s in STAGES}, correct, auto),
        "transition": breakdown(
            {"Next to a stage change": near, "Inside a stable run": ~near}, correct, auto
        ),
        "age_group": breakdown({g: np.isin(subject, p) for g, p in ages.items()}, correct, auto),
        "person": breakdown({int(s): subject == s for p in ages.values() for s in p}, correct, auto),
    }
    result["share_of_errors_near_transition"] = float(near[~correct].mean())
    n1 = stage == "N1"
    result["n1_scored_as"] = {
        s: float((predicted[n1] == i).mean()) for i, s in enumerate(STAGES)
    }
    return result


def draw_panel(ax, groups, title):
    y = np.arange(len(groups))
    for offset, (key, (label, color)) in zip((-0.19, 0.19), SERIES.items()):
        values = [g[key] for g in groups.values()]
        bars = ax.barh(y + offset, values, height=0.34, color=color, label=label)
        ax.bar_label(bars, [f"{v:.0%}" for v in values], padding=3, color=INK, fontsize=8)
    ax.set_yticks(y, [str(k) for k in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([])  # every bar carries its value
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)


def draw(errors, path):
    fig = plt.figure(figsize=(11, 9), layout="constrained")
    fig.get_layout_engine().set(wspace=0.06, hspace=0.05, rect=(0, 0, 1, 0.94))
    grid = fig.add_gridspec(3, 2)
    age = {f"Age {g.replace('-', '–')}": v for g, v in errors["age_group"].items()}
    group_of = {s: g for g, p in config.SUBJECTS_BY_AGE_GROUP.items() for s in p}
    people = {f"{s} ({group_of[int(s)].replace('-', '–')})": v for s, v in errors["person"].items()}
    draw_panel(fig.add_subplot(grid[0, 0]), errors["stage"], "By true stage")
    draw_panel(fig.add_subplot(grid[1, 0]), age, "By age group")
    draw_panel(fig.add_subplot(grid[2, 0]), errors["transition"], "By closeness to a stage change")
    draw_panel(fig.add_subplot(grid[:, 1]), people, "By person (age group)")
    fig.suptitle("Share of segments the model gets wrong", x=0.01, y=0.99, ha="left",
                 color=INK, fontsize=14)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, labelcolor=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    metrics = json.loads(METRICS_PATH.read_text())
    data = load_predictions(metrics["headline_model"])
    _, arrays = evaluate(data)
    metrics["errors"] = analyse(data, arrays)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    draw(metrics["errors"], config.RESULTS_DIR / "error_analysis.png")
    print(f"Analysed errors for {metrics['headline_model']} at the {HEADLINE_LIMIT:.0%} limit")
