"""Load Sleep Cassette nights as labelled 30-second segments."""
from dataclasses import dataclass

import mne
import numpy as np

import config

SEGMENT_SECONDS = 30
WAKE_PADDING = 60  # segments of wake kept each side of sleep (30 minutes)

FAST_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]  # 100 Hz
EMG_CHANNEL = "EMG submental"  # 1 Hz

STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
    "Sleep stage ?": None,  # unscored: dropped
    "Movement time": None,  # dropped
}


@dataclass
class Night:
    subject: int
    night: int
    segment: np.ndarray  # position in the full recording; gaps = dropped segments
    stage: np.ndarray  # W, N1, N2, N3 or REM
    signals: np.ndarray  # volts, (segments, FAST_CHANNELS, 3000 samples)
    emg: np.ndarray  # volts, (segments, 30 samples)


def night_files(subject, night):
    """Return the (recording, hypnogram) paths for one night."""
    prefix = f"SC4{subject:02d}{night}"
    paths = []
    for kind in ("PSG", "Hypnogram"):
        found = list(config.CASSETTE_DIR.glob(f"{prefix}*-{kind}.edf"))
        if len(found) != 1:
            raise FileNotFoundError(
                f"Expected one {kind} file for subject {subject}, night {night}; "
                f"found {len(found)}"
            )
        paths.append(found[0])
    return tuple(paths)


def available_nights(subjects):
    """List the (subject, night) pairs on disk for these people."""
    return [
        (s, n)
        for s in subjects
        for n in (1, 2)
        if any(config.CASSETTE_DIR.glob(f"SC4{s:02d}{n}*-PSG.edf"))
    ]


def expand_labels(onsets, durations, descriptions):
    """Turn scored blocks into one stage (or None) per 30-second segment."""
    stages = []
    for onset, duration, description in zip(onsets, durations, descriptions):
        if onset != len(stages) * SEGMENT_SECONDS or duration % SEGMENT_SECONDS:
            raise ValueError(f"Label at {onset} s is off the 30-second grid")
        # An unknown label raises KeyError rather than being dropped.
        stages += [STAGE_MAP[description]] * int(duration // SEGMENT_SECONDS)
    return stages


def select_segments(stages):
    """Return positions to keep: sleep plus padding, without dropped segments."""
    asleep = [i for i, s in enumerate(stages) if s not in (None, "W")]
    if not asleep:
        raise ValueError("No sleep found in this night")
    start = max(0, asleep[0] - WAKE_PADDING)
    stop = min(len(stages), asleep[-1] + 1 + WAKE_PADDING)
    return np.array([i for i in range(start, stop) if stages[i] is not None])


def load_labels(hypnogram_path, n_segments):
    """Return (segment, stage) for one night of n_segments full segments."""
    notes = mne.read_annotations(hypnogram_path)
    stages = expand_labels(notes.onset, notes.duration, notes.description)
    # Hypnograms can run past the end of the recording.
    stages = stages[:n_segments]
    segment = select_segments(stages)
    return segment, np.array([stages[i] for i in segment])


def cut_segments(raw, segment):
    """Return (segments, channels, samples) for the given segment positions."""
    size = int(raw.info["sfreq"] * SEGMENT_SECONDS)
    first, last = segment[0], segment[-1]
    data = raw.get_data(start=first * size, stop=(last + 1) * size)
    data = data.reshape(len(raw.ch_names), last - first + 1, size)
    return data.transpose(1, 0, 2)[segment - first]


def load_night(subject, night):
    """Load one night. EMG is read separately so MNE keeps its true 1 Hz rate."""
    psg_path, hypnogram_path = night_files(subject, night)
    fast = mne.io.read_raw_edf(psg_path, include=FAST_CHANNELS, verbose="warning")
    emg = mne.io.read_raw_edf(psg_path, include=[EMG_CHANNEL], verbose="warning")
    if fast.ch_names != FAST_CHANNELS or emg.ch_names != [EMG_CHANNEL]:
        raise ValueError(f"Unexpected channels in {psg_path.name}")
    if fast.info["sfreq"] != 100 or emg.info["sfreq"] != 1:
        raise ValueError(f"Unexpected sampling rate in {psg_path.name}")

    n_segments = emg.n_times // SEGMENT_SECONDS
    segment, stage = load_labels(hypnogram_path, n_segments)
    return Night(
        subject=subject,
        night=night,
        segment=segment,
        stage=stage,
        signals=cut_segments(fast, segment),
        emg=cut_segments(emg, segment)[:, 0, :],
    )
