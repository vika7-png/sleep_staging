import numpy as np

from src.download import wanted_files
from src.errors import breakdown, next_to_transition


def test_transition_ignores_gaps_nights_and_people():
    #            same run | change | gap     | new night | new person
    subject = np.array([1, 1, 1, 1, 1, 2])
    night = np.array([1, 1, 1, 1, 2, 2])
    segment = np.array([1, 2, 3, 5, 6, 7])
    stage = np.array(["W", "W", "N1", "N2", "N3", "W"])
    assert next_to_transition(subject, night, segment, stage).tolist() == [
        False, True, True, False, False, False
    ]


def test_breakdown_separates_all_and_auto_scored_error():
    correct = np.array([True, False, True, False])
    auto = np.array([True, True, False, False])
    row = breakdown({"x": np.ones(4, bool)}, correct, auto)["x"]
    assert row == {"segments": 4, "all_error": 0.5, "auto_share": 0.5, "auto_error": 0.5}


def test_download_list_keeps_only_wanted_people():
    text = (
        "aa sleep-cassette/SC4011E0-PSG.edf\n"
        "bb sleep-cassette/SC4021E0-PSG.edf\n"
        "cc sleep-telemetry/ST7011J0-PSG.edf\n"
        "dd RECORDS\n"
    )
    assert wanted_files(text, {1}) == {"sleep-cassette/SC4011E0-PSG.edf": "aa"}
