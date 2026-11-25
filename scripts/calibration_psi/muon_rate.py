"""Read muon-sensor timestamp files (.bin: little-endian uint64, Unix time in ms),
remove periodic ~100 ms bursts (not muons), and plot the count rate.

Usage:  python muon_rate.py [file.bin] [bin_minutes]
        (without arguments, DEFAULT_FILE at the bottom is used, e.g. VS Code Run button)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Burst filter: remove only the periodic ~100 ms noise pattern.
# An event is removed if it is part of a run of >= BURST_MIN_RUN consecutive
# intervals of 95-120 ms. For random muons at ~40/h the chance of even two such
# intervals in a row is ~1e-7, so real muons (including close pairs) are kept.
BURST_MIN_MS, BURST_MAX_MS, BURST_MIN_RUN = 95, 120, 2

# Time windows to exclude completely (local time), e.g. when the setup was handled.
# Format: ("YYYY-MM-DD HH:MM[:SS]", "YYYY-MM-DD HH:MM[:SS]")
# Remove or change these entries when you analyse a different file!
EXCLUDE = [
    # timestamps_27_05_2024: disturbed from 11:04:50 until the end of the file
    ("2024-05-30 11:04:50", "2024-05-30 12:07:00"),
]


def load(path):
    t = np.fromfile(path, dtype="<u8").astype(np.int64)
    return np.sort(t)


def burst_mask(t):
    d = np.diff(t)
    periodic = (d >= BURST_MIN_MS) & (d <= BURST_MAX_MS)
    bad = np.zeros(len(t), bool)
    i = 0
    while i < len(periodic):
        if periodic[i]:
            j = i
            while j < len(periodic) and periodic[j]:
                j += 1
            if j - i >= BURST_MIN_RUN:
                bad[i:j + 1] = True
            i = j
        else:
            i += 1
    return bad


def exclude_mask(t):
    bad = np.zeros(len(t), bool)
    for a, b in EXCLUDE:
        ta = pd.Timestamp(a, tz="Europe/Zurich").value // 10**6
        tb = pd.Timestamp(b, tz="Europe/Zurich").value // 10**6
        bad |= (t >= ta) & (t < tb)
    return bad


def main(path, bin_min=60):
    t = load(path)
    burst = burst_mask(t)
    excl = exclude_mask(t)
    bad = burst | excl
    good = t[~bad]
    times = pd.to_datetime(good, unit="ms", utc=True).tz_convert("Europe/Zurich")
    counts = pd.Series(1, index=times).resample(f"{bin_min}min").sum()
    # live time per bin in hours (first/last bins are only partially covered)
    start = pd.to_datetime(t[0], unit="ms", utc=True).tz_convert("Europe/Zurich")
    end = pd.to_datetime(t[-1], unit="ms", utc=True).tz_convert("Europe/Zurich")
    edges_lo = counts.index
    edges_hi = edges_lo + pd.Timedelta(minutes=bin_min)
    def overlap_h(a, b):
        return np.clip((np.minimum(edges_hi, b) - np.maximum(edges_lo, a)).total_seconds(), 0, None) / 3600
    live = np.asarray(overlap_h(start, end))
    for a, b in EXCLUDE:  # excluded windows are not counted as measuring time
        live = live - np.asarray(overlap_h(pd.Timestamp(a, tz="Europe/Zurich"),
                                           pd.Timestamp(b, tz="Europe/Zurich")))
    keep = live > 0.25 * bin_min / 60       # drop bins with <25 % coverage
    counts, live = counts[keep], live[keep]
    rate = counts / live                     # counts per hour
    err = np.sqrt(counts) / live

    excl_h = sum((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() / 3600 for a, b in EXCLUDE)
    T_h = (t[-1] - t[0]) / 3.6e6 - excl_h
    print(f"File: {path}")
    print(f"Span: {times[0]} -> {times[-1]}  ({T_h:.1f} h)")
    print(f"Events: {len(t)} total, {burst.sum()} removed as 100 ms bursts, "
          f"{(excl & ~burst).sum()} in excluded windows, {len(good)} kept")
    print(f"Mean rate (kept): {len(good) / T_h:.1f} /h  "
          f"(rel. stat. error over run: {1 / np.sqrt(len(good)):.2%})")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.errorbar(rate.index, rate.values, yerr=err.values, fmt="o", ms=3, capsize=2)
    ax.set_ylabel("Count rate [1/h]")
    ax.set_xlabel("Local time (Europe/Zurich)")
    ax.set_title(f"Muon count rate, {bin_min}-min bins (100 ms bursts removed)")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    out = path + "_rate.png"   # saved next to the data file
    fig.savefig(out, dpi=130)
    print("Plot saved:", out)


# defaults, used when you press Run in VS Code (no arguments)
DEFAULT_FILE = "timestamps_27_05_2024.bin.bak2"   # looked for next to this script
DEFAULT_BIN_MIN = 60

if __name__ == "__main__":
    from pathlib import Path
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = str(Path(__file__).parent / DEFAULT_FILE)
    bin_min = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_BIN_MIN
    main(path, bin_min)
