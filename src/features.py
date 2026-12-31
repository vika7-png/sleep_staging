"""Compute 49 features per segment. Run: python -m src.features

Saves one row per person, night and segment to the `features` table.
"""
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
from scipy import stats
from scipy.signal import get_window

import config
from src.load import available_nights, load_night

DB_PATH = config.DATA_DIR / "sleep.duckdb"
ALL_SUBJECTS = sorted({*config.PROJECT_SUBJECTS, *config.BENCHMARK_SUBJECTS})

SFREQ = 100
WINDOW = 400  # samples: 4-second windows, half overlapping
BANDS = {  # Hz, upper edge excluded
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "sigma": (12, 16),
    "beta": (16, 30),
}
CHANNELS = ["fpz", "pz", "eog"]  # same order as load.FAST_CHANNELS
PAIRS = [(0, 1), (0, 2), (1, 2)]
COHERENCE_BANDS = ["delta", "theta", "alpha", "sigma"]


def spectra(x):
    """Return (frequencies, complex spectra) as (segments, channels, windows, freqs)."""
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=-1)
    windows = windows[..., :: WINDOW // 2, :]
    windows = windows - windows.mean(axis=-1, keepdims=True)
    freqs = np.fft.rfftfreq(WINDOW, 1 / SFREQ)
    return freqs, np.fft.rfft(windows * get_window("hann", WINDOW), axis=-1)


def permutation_entropy(x, order, delay):
    """Entropy of the up/down patterns in a time-delay embedding of each row."""
    n = x.shape[1] - (order - 1) * delay
    embedded = np.stack([x[:, i * delay : i * delay + n] for i in range(order)], -1)
    codes = np.argsort(embedded, axis=-1, kind="stable") @ order ** np.arange(order)
    shares = np.stack([(codes == c).mean(axis=1) for c in np.unique(codes)], -1)
    return stats.entropy(shares, axis=1)


def spectral_features(x):
    """Band shares, total power, spectral entropy, coherence and slow correlation."""
    freqs, z = spectra(x)
    power = (np.abs(z) ** 2).mean(axis=2)
    in_band = {b: (freqs >= lo) & (freqs < hi) for b, (lo, hi) in BANDS.items()}
    used = np.logical_or.reduce(list(in_band.values()))
    total = power[..., used].sum(axis=-1)

    out = {}
    for i, channel in enumerate(CHANNELS):
        if channel != "eog":
            for band, mask in in_band.items():
                out[f"{channel}_{band}"] = power[:, i, mask].sum(axis=-1) / total[:, i]
        out[f"{channel}_log_power"] = np.log(total[:, i])
        out[f"{channel}_spectral_entropy"] = stats.entropy(power[:, i, used], axis=1)

    slow = in_band["delta"]
    for i, j in PAIRS:
        pair = f"{CHANNELS[i]}_{CHANNELS[j]}"
        cross = (z[:, i] * z[:, j].conj()).mean(axis=1)
        coherence = np.abs(cross) ** 2 / (power[:, i] * power[:, j])
        for band in COHERENCE_BANDS:
            out[f"{pair}_coh_{band}"] = coherence[:, in_band[band]].mean(axis=-1)
        out[f"{pair}_slow_corr"] = cross.real[:, slow].sum(axis=-1) / np.sqrt(
            power[:, i, slow].sum(axis=-1) * power[:, j, slow].sum(axis=-1)
        )
    return out


def shape_features(x):
    """Hjorth mobility and complexity, kurtosis and permutation entropy."""
    out = {}
    for i, channel in enumerate(CHANNELS):
        s = x[:, i]
        d1, d2 = np.diff(s), np.diff(s, 2)
        mobility = np.sqrt(d1.var(axis=1) / s.var(axis=1))
        out[f"{channel}_mobility"] = mobility
        out[f"{channel}_complexity"] = np.sqrt(d2.var(axis=1) / d1.var(axis=1)) / mobility
        out[f"{channel}_kurtosis"] = stats.kurtosis(s, axis=1)
        out[f"{channel}_perm_entropy_fast"] = permutation_entropy(s, order=3, delay=1)
        out[f"{channel}_perm_entropy_slow"] = permutation_entropy(s, order=4, delay=3)
    return out


def emg_features(emg):
    """Level only: the EMG is a 1 Hz signal, so it has no usable frequencies."""
    return {
        "emg_mean": emg.mean(axis=1),
        "emg_max": emg.max(axis=1),
        "emg_sd": emg.std(axis=1),
    }


def compute_features(signals, emg):
    """Return {feature name: one value per segment}. Inputs are in volts."""
    x = signals * 1e6
    out = spectral_features(x) | shape_features(x) | emg_features(emg * 1e6)
    bad = [name for name, values in out.items() if not np.isfinite(values).all()]
    if bad:
        raise ValueError(f"Missing or infinite values in {bad}")
    return out


def night_table(key):
    """Return the table columns for one (subject, night)."""
    data = load_night(*key)
    n = len(data.segment)
    return {
        "subject": np.full(n, data.subject),
        "night": np.full(n, data.night),
        "segment": data.segment,
        "stage": data.stage,
    } | compute_features(data.signals, data.emg)


def save_table(nights, path):
    """Replace the `features` table with these nights."""
    table = {c: np.concatenate([n[c] for n in nights]) for c in nights[0]}
    table["stage"] = table["stage"].astype(object)
    with duckdb.connect(str(path)) as con:
        con.register("new_rows", table)
        con.execute(
            "CREATE OR REPLACE TABLE features AS "
            "SELECT * FROM new_rows ORDER BY subject, night, segment"
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        nights = list(pool.map(night_table, available_nights(ALL_SUBJECTS)))
    save_table(nights, DB_PATH)
    print(f"Saved {sum(len(n['stage']) for n in nights):,} rows to {DB_PATH}")
