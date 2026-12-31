import duckdb
import numpy as np
import pytest

import config
from src import features

T = np.arange(3000) / features.SFREQ


def make_inputs(fpz, pz, eog):
    """One segment, in volts, with a varying EMG level."""
    return np.stack([fpz, pz, eog])[None] * 1e-6, np.arange(30.0)[None] * 1e-6


@pytest.fixture
def noise():
    return np.random.default_rng(config.SEED).normal(size=(3, 3000))


@pytest.mark.parametrize(
    "hz, band", [(2, "delta"), (6, "theta"), (10, "alpha"), (14, "sigma"), (20, "beta")]
)
def test_sine_lands_in_its_band(noise, hz, band):
    wave = 50 * np.sin(2 * np.pi * hz * T)
    out = features.compute_features(*make_inputs(wave + noise[0], noise[1], noise[2]))
    assert out[f"fpz_{band}"][0] > 0.95
    assert out["fpz_spectral_entropy"][0] < out["pz_spectral_entropy"][0]


def test_band_shares_sum_to_one(noise):
    out = features.compute_features(*make_inputs(*noise))
    assert sum(out[f"fpz_{b}"][0] for b in features.BANDS) == pytest.approx(1)


def test_synchrony_of_copied_flipped_and_unrelated_channels(noise):
    out = features.compute_features(*make_inputs(noise[0], noise[1], -noise[0]))
    assert out["fpz_eog_coh_alpha"][0] == pytest.approx(1)
    assert out["fpz_eog_slow_corr"][0] == pytest.approx(-1)
    assert out["fpz_pz_coh_alpha"][0] < 0.3


def test_permutation_entropy_extremes(noise):
    rows = np.stack([np.arange(3000.0), noise[0]])
    ramp, random = features.permutation_entropy(rows, order=3, delay=1)
    assert ramp == pytest.approx(0)
    assert random == pytest.approx(np.log(6), abs=0.01)


def test_emg_gives_level_features_only(noise):
    out = features.compute_features(*make_inputs(*noise))
    assert [n for n in out if "emg" in n] == ["emg_mean", "emg_max", "emg_sd"]
    assert out["emg_mean"][0] == pytest.approx(14.5)
    assert out["emg_max"][0] == pytest.approx(29)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # flat input divides by zero
def test_flat_signal_raises(noise):
    with pytest.raises(ValueError, match="Missing or infinite"):
        features.compute_features(*make_inputs(np.zeros(3000), noise[1], noise[2]))


def test_saved_table_has_one_complete_row_per_segment(tmp_path):
    night = features.night_table((1, 1))
    path = tmp_path / "test.duckdb"
    features.save_table([night], path)
    with duckdb.connect(str(path)) as con:
        rows = con.execute("SELECT * FROM features").fetchall()
        keys = con.execute(
            "SELECT count(DISTINCT (subject, night, segment)) FROM features"
        ).fetchone()[0]
    assert len(rows) == keys == len(night["segment"])
    assert len(rows[0]) == 4 + 49
    assert all(value is not None for row in rows for value in row)
