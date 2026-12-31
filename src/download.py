"""Download the recordings this project needs. Run: python -m src.download

Files already in data/ are kept. Every file is checked against PhysioNet's list.
"""
import hashlib
import shutil
import urllib.request

import config
from src.features import ALL_SUBJECTS

BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0/"
CHECKSUMS = "SHA256SUMS.txt"


def fetch(name):
    """Download to a temporary name first, so a broken download is never kept."""
    target = config.DATA_DIR / name
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
        with open(partial, "wb") as file:
            shutil.copyfileobj(response, file)
    partial.replace(target)


def wanted_files(checksum_text, subjects):
    """Return {file name: checksum} for these people's cassette recordings."""
    pairs = [line.split() for line in checksum_text.splitlines() if line.strip()]
    prefix = "sleep-cassette/SC4"
    return {
        name: digest
        for digest, name in pairs
        if name.startswith(prefix)
        and name.endswith(".edf")
        and int(name[len(prefix) : len(prefix) + 2]) in subjects
    }


def matches(path, digest):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == digest


if __name__ == "__main__":
    if not (config.DATA_DIR / CHECKSUMS).exists():
        fetch(CHECKSUMS)
    files = wanted_files((config.DATA_DIR / CHECKSUMS).read_text(), ALL_SUBJECTS)
    missing = [name for name in files if not (config.DATA_DIR / name).exists()]
    for i, name in enumerate(missing, 1):
        print(f"Downloading {i} of {len(missing)}: {name}", flush=True)
        fetch(name)
    bad = [n for n, digest in files.items() if not matches(config.DATA_DIR / n, digest)]
    if bad:
        raise SystemExit(f"Wrong checksum; delete these and run again: {bad}")
    print(f"All {len(files)} files are present and match their checksums")
