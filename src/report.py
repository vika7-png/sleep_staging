"""Write README.md from README.template.md. Run: python -m src.report

Every result in the README comes from results/metrics.json.
"""
import json

import config
from src.triage import METRICS_PATH, NAMES

TEMPLATE_PATH = config.ROOT / "README.template.md"
README_PATH = config.ROOT / "README.md"
SHARE_TARGET = 0.50


def model_table(models):
    lines = [
        "| Model | Macro F1 | N1 F1 | Auto-scored, aiming for 5% error | Error achieved |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, m in models.items():
        p = m["operating_points"]["0.05"]
        lines.append(
            f"| {NAMES[name]} | {m['macro_f1']:.2f} | {m['stage_f1']['N1']:.2f} "
            f"| {p['share']:.0%} | {p['error']:.1%} |"
        )
    return "\n".join(lines)


def render(template, metrics):
    name = metrics["headline_model"]
    m = metrics["models"][name]
    p5, p10 = (m["operating_points"][k] for k in ("0.05", "0.1"))
    met = p5["share"] >= SHARE_TARGET and p5["error"] <= metrics["error_limit"]
    values = {
        "metrics": metrics, "m": m, "p5": p5, "p10": p10, "e": metrics["errors"],
        "bench": metrics["benchmark"], "pub": metrics["published"],
        "model": NAMES[name], "model_table": model_table(metrics["models"]),
        "target": SHARE_TARGET, "target_verdict": "met" if met else "not met",
    }
    return template.format(**values)


if __name__ == "__main__":
    metrics = json.loads(METRICS_PATH.read_text())
    README_PATH.write_text(render(TEMPLATE_PATH.read_text(), metrics))
    print("Wrote README.md")
