"""Choose thresholds, measure the automation trade-off and draw the chart.

Run: python -m src.triage   (writes results/metrics.json and automation_curve.png)

Auto-scored: the model's top-stage probability is at or above the threshold.
Error: the share of auto-scored segments that disagree with the technician.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score

import config
from src.load import SEGMENT_SECONDS
from src.train import STAGES, predictions_path

MODELS = ["logistic", "xgboost", "average"]  # simplest first
ERROR_LIMITS = [0.05, 0.10]
HEADLINE_LIMIT = 0.05
RESAMPLES = 1000
SIMPLER_MODEL_MARGIN = 0.01  # a more complex model must gain more than this share
SHARE_GRID = np.linspace(0.05, 1, 96)
METRICS_PATH = config.RESULTS_DIR / "metrics.json"
FAULTY_NIGHT = (35, 1)  # Pz-Oz is a near copy of the EOG channel

# Figures from other studies, quoted beside the results.
PUBLISHED = {
    "human_agreement_with_majority": 0.826,
    "n1_kappa": 0.24,
    "overall_kappa": 0.76,
    "benchmark_macro_f1": [0.80, 0.81],
}


def pick_threshold(confidence, correct, limit):
    """Lowest threshold whose auto-scored segments have error at or below limit."""
    order = np.argsort(-confidence, kind="stable")
    conf = confidence[order]
    error = np.cumsum(~correct[order]) / np.arange(1, len(conf) + 1)
    last_of_tie = np.append(conf[:-1] != conf[1:], True)
    ok = np.flatnonzero(last_of_tie & (error <= limit))
    return float(conf[ok[-1]]) if len(ok) else np.inf  # inf: automate nothing


def share_and_error(auto, correct):
    """Return (share auto-scored, error among auto-scored)."""
    return float(auto.mean()), float((~correct[auto]).mean()) if auto.any() else 0.0


def resample_people(subject, rng):
    """Draw as many people as there are, with replacement: one weight per row."""
    people, row = np.unique(subject, return_inverse=True)
    draws = rng.integers(len(people), size=len(people))
    return np.bincount(draws, minlength=len(people))[row]


def bootstrap(subject, confidence, correct, autos):
    """95% bands for each operating point and for error along the curve."""
    rng = np.random.default_rng(config.SEED)
    order = np.argsort(-confidence, kind="stable")
    wrong = ~correct
    points = {limit: [] for limit in autos}
    curves = []
    for _ in range(RESAMPLES):
        w = resample_people(subject, rng)
        for limit, auto in autos.items():
            n_auto = w[auto].sum()
            points[limit].append(
                (n_auto / w.sum(), w[auto & wrong].sum() / max(n_auto, 1))
            )
        seen = np.cumsum(w[order])
        error = np.cumsum((w * wrong)[order]) / np.maximum(seen, 1)
        curves.append(np.interp(SHARE_GRID, seen / seen[-1], error))
    bands = {k: np.percentile(v, [2.5, 97.5], axis=0) for k, v in points.items()}
    return bands, np.percentile(curves, [2.5, 97.5], axis=0)


def in_sleep_period(subject, night, stage):
    """True from the first to the last sleep segment of each night."""
    keep = np.zeros(len(stage), bool)
    for s, n in np.unique(np.stack([subject, night], 1), axis=0):
        rows = np.flatnonzero((subject == s) & (night == n))
        asleep = rows[stage[rows] != "W"]
        keep[asleep[0] : asleep[-1] + 1] = True
    return keep


def choose_on_inner(data, y, rows=None):
    """For each fold pick class weighting, then thresholds, from inner predictions.

    Returns held-out probabilities, a threshold per row and limit, and the choices.
    """
    rows = np.ones(len(y), bool) if rows is None else rows
    proba = np.zeros((len(y), len(STAGES)))
    thresholds = {limit: np.zeros(len(y)) for limit in ERROR_LIMITS}
    choices = []
    for fold in np.unique(data["fold"]):
        held_out = data["fold"] == fold
        train = ~held_out & rows
        options = {}
        for kind in ("plain", "weighted"):
            p = data[f"{kind}_inner"][fold][train]
            conf, correct = p.max(1), p.argmax(1) == y[train]
            cuts = {lim: pick_threshold(conf, correct, lim) for lim in ERROR_LIMITS}
            share = float((conf >= cuts[HEADLINE_LIMIT]).mean())
            options[kind] = (share, cuts)
        best = max(options, key=lambda kind: options[kind][0])  # tie: plain
        share, cuts = options[best]
        proba[held_out] = data[f"{best}_outer"][held_out]
        for limit in ERROR_LIMITS:
            thresholds[limit][held_out] = cuts[limit]
        choices.append(
            {
                "weights": best,
                "inner_share": share,
                "inner_share_plain": options["plain"][0],
                "inner_share_weighted": options["weighted"][0],
                "thresholds": {str(k): v for k, v in cuts.items()},
            }
        )
    return proba, thresholds, choices


def f1_summary(y, predicted):
    each = f1_score(y, predicted, average=None, labels=range(len(STAGES)))
    return {"macro_f1": float(each.mean()), "stage_f1": dict(zip(STAGES, each.tolist()))}


def evaluate(data):
    """Return (metrics, arrays for charts) for one model."""
    y = np.array([STAGES.index(s) for s in data["stage"]])
    subject, night, stage = data["subject"], data["night"], data["stage"]
    proba, thresholds, choices = choose_on_inner(data, y)
    confidence, predicted = proba.max(1), proba.argmax(1)
    correct = predicted == y
    autos = {limit: confidence >= t for limit, t in thresholds.items()}
    bands, curve_band = bootstrap(subject, confidence, correct, autos)

    points = {}
    for limit, auto in autos.items():
        share, error = share_and_error(auto, correct)
        (share_lo, error_lo), (share_hi, error_hi) = bands[limit].tolist()
        points[str(limit)] = {
            "share": share, "share_ci": [share_lo, share_hi],
            "error": error, "error_ci": [error_lo, error_hi],
        }

    auto = autos[HEADLINE_LIMIT]
    per_person = {
        int(s): dict(
            zip(("share", "error"), share_and_error(auto[subject == s], correct[subject == s]))
        )
        for s in np.unique(subject)
    }
    worst = max(per_person, key=lambda s: per_person[s]["error"])

    asleep = in_sleep_period(subject, night, stage)
    p2, t2, _ = choose_on_inner(data, y, rows=asleep)
    repicked = share_and_error(
        (p2.max(1) >= t2[HEADLINE_LIMIT])[asleep], (p2.argmax(1) == y)[asleep]
    )
    same = share_and_error(auto[asleep], correct[asleep])
    good = ~((subject == FAULTY_NIGHT[0]) & (night == FAULTY_NIGHT[1]))
    without_fault = share_and_error(auto[good], correct[good])
    p3, t3, _ = choose_on_inner(data, y, rows=good)
    without_fault_repicked = share_and_error(
        (p3.max(1) >= t3[HEADLINE_LIMIT])[good], (p3.argmax(1) == y)[good]
    )

    is_n1 = stage == "N1"
    metrics = {
        **f1_summary(y, predicted),
        "macro_f1_plain": f1_summary(y, data["plain_outer"].argmax(1))["macro_f1"],
        "macro_f1_weighted": f1_summary(y, data["weighted_outer"].argmax(1))["macro_f1"],
        "accuracy": float(correct.mean()),
        "inner_share": float(np.mean([c["inner_share"] for c in choices])),
        "operating_points": points,
        "stage_auto_scored": {
            s: dict(zip(("share", "error"), share_and_error(auto[stage == s], correct[stage == s])))
            for s in STAGES
        },
        "n1_auto_scored_wrongly": float((auto & ~correct)[is_n1].mean()),
        "worst_person": {"subject": worst, **per_person[worst]},
        "per_person": per_person,
        "people_over_limit": sum(p["error"] > HEADLINE_LIMIT for p in per_person.values()),
        "without_padded_wake": {
            "same_thresholds": dict(zip(("share", "error"), same)),
            "thresholds_repicked": dict(zip(("share", "error"), repicked)),
        },
        "without_faulty_night": {
            "same_thresholds": dict(zip(("share", "error"), without_fault)),
            "thresholds_repicked": dict(zip(("share", "error"), without_fault_repicked)),
        },
        "folds": choices,
    }

    order = np.argsort(-confidence, kind="stable")
    error = np.cumsum(~correct[order]) / np.arange(1, len(y) + 1)
    curve = np.interp(SHARE_GRID, np.arange(1, len(y) + 1) / len(y), error)
    arrays = {
        "curve": curve, "band": curve_band, "auto": auto,
        "correct": correct, "predicted": predicted, "confidence": confidence,
    }
    return metrics, arrays


def headline_model(models):
    """Pick on inner results: the simplest model unless a later one clearly wins."""
    best = None
    for name in [m for m in MODELS if m in models]:
        if best is None or (
            models[name]["inner_share"] - models[best]["inner_share"] > SIMPLER_MODEL_MARGIN
        ):
            best = name
    return best


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"logistic": "#f47230", "xgboost": "#257de0", "average": "#00b894"}
NAMES = {
    "logistic": "Logistic regression",
    "xgboost": "XGBoost",
    "average": "Average of the two",
}


def draw_curve(metrics, arrays, path):
    """Share auto-scored against error, with bands from resampling people."""
    headline = metrics["headline_model"]
    fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    ax.fill_between(
        SHARE_GRID, *arrays[headline]["band"], color=COLORS[headline], alpha=0.16,
        linewidth=0, label=f"{NAMES[headline]}, 95% band",
    )
    for name in arrays:
        ax.plot(SHARE_GRID, arrays[name]["curve"], color=COLORS[name], linewidth=2,
                label=NAMES[name])
    for limit, p in metrics["models"][headline]["operating_points"].items():
        ax.errorbar(
            p["share"], p["error"],
            xerr=np.abs(np.array(p["share_ci"])[:, None] - p["share"]),
            yerr=np.abs(np.array(p["error_ci"])[:, None] - p["error"]),
            fmt="o", markersize=8, color=INK, ecolor=INK, elinewidth=1,
            markeredgecolor="white", zorder=5,
        )
        ax.annotate(
            f"Aim: {float(limit):.0%} error\n{p['share']:.0%} auto-scored, "
            f"{p['error']:.1%} wrong",
            (p["share"], p["error"]), xytext=(12, -40), textcoords="offset points",
            ha="left", color=INK, fontsize=9,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    ax.set_xlabel("Share of segments auto-scored", color=MUTED)
    ax.set_ylabel("Auto-scored segments that are wrong", color=MUTED)
    ax.set_title("How much sleep scoring can be automated, and at what error",
                 loc="left", color=INK, fontsize=13)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load_predictions(name):
    """Load one model's predictions, or average the two trained models."""
    if name == "average":
        first, second = load_predictions("logistic"), load_predictions("xgboost")
        for key in ("subject", "night", "segment"):
            if not np.array_equal(first[key], second[key]):
                raise ValueError("The two models' predictions are not aligned")
        proba = [k for k in first if k.endswith(("_outer", "_inner"))]
        return first | {k: (first[k] + second[k]) / 2 for k in proba}
    with np.load(predictions_path(name)) as saved:
        return dict(saved)


def run(names):
    """Evaluate the models and return (metrics, arrays)."""
    data = {name: load_predictions(name) for name in names}
    results = {name: evaluate(d) for name, d in data.items()}
    any_data = data[names[0]]
    models = {name: metrics for name, (metrics, _) in results.items()}
    metrics = {
        "people": len(np.unique(any_data["subject"])),
        "nights": len(np.unique(np.stack([any_data["subject"], any_data["night"]]), axis=1).T),
        "segments": len(any_data["stage"]),
        "segment_seconds": SEGMENT_SECONDS,
        "error_limit": HEADLINE_LIMIT,
        "resamples": RESAMPLES,
        "headline_model": headline_model(models),
        "models": models,
        "published": PUBLISHED,
    }
    return metrics, {name: arrays for name, (_, arrays) in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", default=MODELS, help=f"from {MODELS}")
    metrics, arrays = run(parser.parse_args().models)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")
    draw_curve(metrics, arrays, config.RESULTS_DIR / "automation_curve.png")
    best = metrics["models"][metrics["headline_model"]]
    point = best["operating_points"][str(HEADLINE_LIMIT)]
    print(f"{metrics['headline_model']}: automates {point['share']:.1%} "
          f"at {point['error']:.1%} error")
