import duckdb
import numpy as np
import pytest

from src.context import add_context


@pytest.fixture
def context():
    """Two people, two nights each. Subject 1, night 1 has no segment 12."""
    rows = []
    for subject, night, segments, level in [
        (1, 1, [10, 11, 13, 14], 0),
        (1, 2, [10, 11, 12, 13], 1000),
        (2, 1, [10, 11, 12, 13], 2000),
        (2, 2, [10, 11, 12, 13], 3000),
    ]:
        rows += [(subject, night, s, "N2", float(level + s)) for s in segments]
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE features (subject INT, night INT, segment INT, "
        "stage VARCHAR, fpz_x DOUBLE)"
    )
    con.executemany("INSERT INTO features VALUES (?, ?, ?, ?, ?)", rows)
    add_context(con)
    result = con.execute("SELECT * FROM context").fetchall()
    names = [c[0] for c in con.description]
    return {row[:3]: dict(zip(names, row)) for row in result}


def test_one_row_per_segment_and_expected_columns(context):
    assert len(context) == 16
    assert list(context[1, 1, 10])[4:] == [
        "fpz_x", "fpz_x_prev", "fpz_x_next", "fpz_x_mean3", "fpz_x_mean5", "fpz_x_z"
    ]


def test_neighbours(context):
    row = context[1, 2, 11]
    assert (row["fpz_x_prev"], row["fpz_x_next"]) == (1010, 1012)
    assert row["fpz_x_mean3"] == 1011
    assert row["fpz_x_mean5"] == 1011.5


def test_no_window_crosses_nights(context):
    # Levels differ by 1,000 between nights, so any leak would be obvious.
    for (subject, night, _), row in context.items():
        level = 1000 * (2 * (subject - 1) + night - 1)
        for name in ("prev", "next", "mean3", "mean5"):
            assert level + 10 <= row[f"fpz_x_{name}"] <= level + 14
    assert context[1, 2, 10]["fpz_x_prev"] == 1010
    assert context[1, 1, 14]["fpz_x_next"] == 14


def test_dropped_segment_is_not_bridged(context):
    assert context[1, 1, 11]["fpz_x_next"] == 11
    assert context[1, 1, 13]["fpz_x_prev"] == 13
    assert context[1, 1, 11]["fpz_x_mean3"] == 10.5


def test_z_scores_use_one_whole_night(context):
    for key in {k[:2] for k in context}:
        z = [row["fpz_x_z"] for k, row in context.items() if k[:2] == key]
        assert np.mean(z) == pytest.approx(0)
        assert np.std(z) == pytest.approx(1)
