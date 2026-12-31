from collections import Counter

import mne
import numpy as np
import pytest

import config
from src import load

PROJECT_NIGHTS = load.available_nights(config.PROJECT_SUBJECTS)
BENCHMARK_NIGHTS = load.available_nights(config.BENCHMARK_SUBJECTS)


def test_benchmark_counts_match_published():
    counts = Counter()
    for subject, night in BENCHMARK_NIGHTS:
        psg, hypnogram = load.night_files(subject, night)
        raw = mne.io.read_raw_edf(psg, include=[load.EMG_CHANNEL], verbose="warning")
        _, stage = load.load_labels(hypnogram, raw.n_times // load.SEGMENT_SECONDS)
        counts.update(stage.tolist())
    del counts["W"]  # no published wake count to compare with
    assert counts == {"N1": 2804, "N2": 17799, "N3": 5703, "REM": 7717}


def test_project_has_two_nights_per_person():
    assert PROJECT_NIGHTS == [(s, n) for s in config.PROJECT_SUBJECTS for n in (1, 2)]


@pytest.mark.parametrize("subject, night", PROJECT_NIGHTS)
def test_project_night_loads(subject, night):
    data = load.load_night(subject, night)
    n = len(data.segment)
    assert data.stage.shape == (n,)
    assert data.signals.shape == (n, 3, 3000)
    assert data.emg.shape == (n, 30)
    assert set(data.stage) <= {"W", "N1", "N2", "N3", "REM"}
    assert (np.diff(data.segment) > 0).all()
    assert np.isfinite(data.signals).all() and np.isfinite(data.emg).all()


def test_segments_line_up_with_recording():
    data = load.load_night(1, 1)
    psg, _ = load.night_files(1, 1)
    raw = mne.io.read_raw_edf(psg, include=load.FAST_CHANNELS, verbose="warning")
    for i in (0, len(data.segment) // 2, -1):
        start = data.segment[i] * 3000
        np.testing.assert_array_equal(
            data.signals[i], raw.get_data(start=start, stop=start + 3000)
        )


def test_stages_3_and_4_merge():
    labels = ["Sleep stage 3", "Sleep stage 4"]
    assert load.expand_labels([0, 60], [60, 30], labels) == ["N3", "N3", "N3"]


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        load.expand_labels([0], [30], ["Sleep stage 5"])


def test_off_grid_label_raises():
    with pytest.raises(ValueError):
        load.expand_labels([0], [45], ["Sleep stage W"])


def test_padding_and_dropped_segments():
    stages = ["W"] * 100 + ["N1", None, "N2"] + ["W"] * 100
    kept = load.select_segments(stages)
    assert kept[0] == 40 and kept[-1] == 162
    assert 101 not in kept
    assert len(kept) == 122
