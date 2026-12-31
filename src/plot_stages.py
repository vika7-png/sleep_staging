"""Plot segments per sleep stage. Run: python -m src.plot_stages"""
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from src.load import available_nights, load_night

STAGES = ["W", "N1", "N2", "N3", "REM"]
BAR, INK, MUTED = "#257de0", "#191919", "#666666"


def count_stages(subjects):
    """Count segments per stage across all nights of these people."""
    counts = Counter()
    for subject, night in available_nights(subjects):
        counts.update(load_night(subject, night).stage.tolist())
    return [counts[stage] for stage in STAGES]


def draw_bars(ax, counts, title, top, width=0.5):
    bars = ax.bar(STAGES, counts, color=BAR, width=width)
    ax.bar_label(bars, [f"{c:,}" for c in counts], padding=2, color=INK, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylim(0, top * 1.12)
    ax.set_yticks([])  # every bar carries its value
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)


def plot_stage_counts(by_group, path):
    """Save one panel for everyone and one per age group."""
    total = [sum(column) for column in zip(*by_group.values())]
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    fig.get_layout_engine().set(wspace=0.08, hspace=0.08)
    grid = fig.add_gridspec(2, len(by_group))

    draw_bars(fig.add_subplot(grid[0, :]), total, "Everyone", max(total), 0.12)
    top = max(max(counts) for counts in by_group.values())
    for i, (group, counts) in enumerate(by_group.items()):
        title = f"Age {group.replace('-', '–')}"
        draw_bars(fig.add_subplot(grid[1, i]), counts, title, top)

    fig.suptitle(
        "30-second segments per sleep stage", x=0.01, ha="left", color=INK, fontsize=14
    )
    fig.supxlabel(
        "Age panels share one scale; the top panel has its own.",
        x=0.01, ha="left", color=MUTED, fontsize=9,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    groups = {g: count_stages(ids) for g, ids in config.SUBJECTS_BY_AGE_GROUP.items()}
    for group, counts in groups.items():
        print(group, dict(zip(STAGES, counts)))
    plot_stage_counts(groups, config.RESULTS_DIR / "stage_counts.png")
