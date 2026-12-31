import json

from src import report


def test_readme_matches_the_metrics():
    metrics = json.loads(report.METRICS_PATH.read_text())
    expected = report.render(report.TEMPLATE_PATH.read_text(), metrics)
    assert report.README_PATH.read_text() == expected
