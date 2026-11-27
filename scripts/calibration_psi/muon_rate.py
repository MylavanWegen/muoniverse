"""Read muon-sensor timestamp files (.bin: little-endian uint64, Unix time in ms),
optionally remove noise (not muons), and plot the count rate.

Usage:  python muon_rate.py [file.bin] [bin_minutes] [--bursts] [--noise100] [--exclude]
        By default the RAW data is plotted (no filtering at all).
          --bursts    remove bursts: clusters of >= PILEUP_MIN events
                      with gaps < PILEUP_GAP_MS (many events within ~1 s)
          --noise100  remove the periodic ~100 ms noise pattern
          --exclude   drop the time windows listed in EXCLUDE (and their live time)
          --filter    all three of the above
          --intervals also save a histogram of the time between events
                      (real muons follow an exponential; noise shows as spikes/pile-up)
        (without arguments, the DEFAULT_* settings at the bottom are used, e.g. VS Code Run button)
        A plain file name is looked up in the raw_data folder from config/local.yaml;
        a full path is used as is.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so scripts/config.py is found
from config import data_file, output_file

# Burst filter: remove only the periodic ~100 ms noise pattern.
# An event is removed if it is part of a run of >= BURST_MIN_RUN consecutive
# intervals of 95-120 ms. For random muons at ~40/h the chance of even two such
# intervals in a row is ~1e-7, so real muons (including close pairs) are kept.
BURST_MIN_MS, BURST_MAX_MS, BURST_MIN_RUN = 95, 120, 2

# Pile-up filter: removes glitches where many events arrive almost at once
# (e.g. 3370 events in 0.5 s, often with identical timestamps).
# A cluster = consecutive events each less than PILEUP_GAP_MS apart; clusters with
# >= PILEUP_MIN events are removed. For random muons at ~1300/h such a cluster
# happens by chance only about once every 3 weeks (and then costs 5 events), so
# real muons are kept. The sub-second duration of a glitch is not removed from
# the live time (negligible).
PILEUP_GAP_MS, PILEUP_MIN = 100, 5

# Time windows to exclude completely (local time), e.g. when the setup was handled.
# Format: ("YYYY-MM-DD HH:MM[:SS]", "YYYY-MM-DD HH:MM[:SS]")
# Use this for periods where the SETUP was disturbed (handling, moving, warm-up);
# short glitches are handled automatically by --bursts.
# Example:  ("2024-06-13 09:49:00", "2024-06-13 10:20:00"),
EXCLUDE = [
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


def pileup_mask(t):
    """True for events that belong to a pile-up cluster (see PILEUP_* above)."""
    if len(t) < 2:
        return np.zeros(len(t), bool)
    grp = np.concatenate([[0], np.cumsum(np.diff(t) >= PILEUP_GAP_MS)])
    size = np.bincount(grp)
    return size[grp] >= PILEUP_MIN


def exclude_mask(t):
    bad = np.zeros(len(t), bool)
    for a, b in EXCLUDE:
        ta = pd.Timestamp(a, tz="Europe/Zurich").value // 10**6
        tb = pd.Timestamp(b, tz="Europe/Zurich").value // 10**6
        bad |= (t >= ta) & (t < tb)
    return bad


def excluded_hours(t0, t1):
    """Hours of the EXCLUDE windows that fall inside [t0, t1] (ms)."""
    total = 0
    for a, b in EXCLUDE:
        ta = pd.Timestamp(a, tz="Europe/Zurich").value // 10**6
        tb = pd.Timestamp(b, tz="Europe/Zurich").value // 10**6
        total += max(0, min(tb, t1) - max(ta, t0))
    return total / 3.6e6


def analyse(path, bursts=False, exclude=False, pileup=False):
    """Load a file and optionally filter it (default: raw, nothing removed).
    Returns N (kept counts), T_h (live time in h), rate and its Poisson error [1/h]."""
    t = load(path)
    burst = burst_mask(t) if bursts else np.zeros(len(t), bool)
    excl = exclude_mask(t) if exclude else np.zeros(len(t), bool)
    pile = pileup_mask(t) if pileup else np.zeros(len(t), bool)
    good = t[~(burst | excl | pile)]
    T_h = (t[-1] - t[0]) / 3.6e6 - (excluded_hours(t[0], t[-1]) if exclude else 0)
    N = len(good)
    return dict(path=path, t=t, burst=burst, excl=excl, pile=pile, good=good,
                N=N, T_h=T_h, rate=N / T_h, rate_err=np.sqrt(N) / T_h,
                bursts=bursts, exclude=exclude, pileup=pileup)


def filter_label(bursts, exclude, pileup=False):
    parts = ((["bursts removed"] if pileup else []) + (["100 ms noise removed"] if bursts else [])
             + (["windows excluded"] if exclude else []))
    return ", ".join(parts) if parts else "raw, unfiltered"


def filter_suffix(bursts, exclude, pileup=False):
    parts = (["bursts"] if pileup else []) + (["noise100"] if bursts else []) + (["excl"] if exclude else [])
    return "_".join(parts) if parts else "raw"


def plot_intervals(good, rate_h, path, label, suffix):
    """Histogram of the time between consecutive events vs. the exponential
    expected for random (Poisson) arrivals at the measured rate."""
    d = np.diff(good) / 1000.0                       # seconds
    r = rate_h / 3600.0                              # events per second
    mean = 1 / r
    edges = np.linspace(0, 6 * mean, 61)             # up to 6 mean intervals
    n = len(d)
    hist, _ = np.histogram(d, edges)
    expected = n * (np.exp(-r * edges[:-1]) - np.exp(-r * edges[1:]))
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(centers, hist, yerr=np.sqrt(np.maximum(hist, 1)), fmt="o", ms=3,
                capsize=2, label="data")
    ax.plot(centers, expected, "r-", lw=1.5, label=f"expected (random, {rate_h:.0f} /h)")
    ax.set_yscale("log")
    ax.set_xlabel("Time between consecutive events [s]")
    ax.set_ylabel("Number of intervals")
    ax.set_title(f"Interval distribution ({label})")
    ax.grid(alpha=0.3, which="both")

    # Pile-up check: very short intervals compared with what chance predicts
    short = 0.05                                      # 50 ms
    n_short = int((d < short).sum())
    exp_short = n * (1 - np.exp(-r * short))
    txt = (f"intervals: {n}\nmean: {d.mean():.2f} s (expected {mean:.2f} s)\n"
           f"< 50 ms: {n_short} (expected {exp_short:.0f})")
    ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    ax.legend(loc="lower left")
    fig.tight_layout()
    out = output_file(f"{Path(path).name}_intervals_{suffix}.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"Intervals: {n_short} below 50 ms (expected {exp_short:.0f} by chance)"
          + ("  -> PILE-UP / noise present!" if n_short > exp_short + 5 * np.sqrt(exp_short) + 5 else ""))
    print("Interval plot saved:", out)


def main(path, bin_min=60, bursts=False, exclude=False, intervals=False, pileup=False):
    r = analyse(path, bursts, exclude, pileup)
    t, burst, excl, good = r["t"], r["burst"], r["excl"], r["good"]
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
    if exclude:
        for a, b in EXCLUDE:  # excluded windows are not counted as measuring time
            live = live - np.asarray(overlap_h(pd.Timestamp(a, tz="Europe/Zurich"),
                                               pd.Timestamp(b, tz="Europe/Zurich")))
    keep = live > 0.25 * bin_min / 60       # drop bins with <25 % coverage
    counts, live = counts[keep], live[keep]
    rate = counts / live                     # counts per hour
    err = np.sqrt(counts) / live

    # Constancy test: are the binned counts consistent with one constant rate?
    # Expected counts per bin = mean rate * live time of that bin (Poisson variance).
    r_mean = counts.sum() / live.sum()
    expected = r_mean * live
    chi2 = float(((counts.values - expected) ** 2 / expected).sum())
    dof = len(counts) - 1
    p = chi2_dist.sf(chi2, dof) if dof > 0 else float("nan")

    T_h = r["T_h"]
    label = filter_label(bursts, exclude, pileup)
    print(f"File: {path}")
    print(f"Filtering: {label}")
    print(f"Span: {times[0]} -> {times[-1]}  ({T_h:.1f} h live time)")
    pile = r["pile"]
    print(f"Events: {len(t)} total, {pile.sum()} removed as bursts, "
          f"{(burst & ~pile).sum()} as 100 ms noise, "
          f"{(excl & ~burst & ~pile).sum()} in excluded windows, {len(good)} kept")
    print(f"Mean rate: {r['rate']:.2f} ± {r['rate_err']:.2f} /h  "
          f"(rel. stat. error {1 / np.sqrt(len(good)):.2%})")
    print(f"Constancy ({bin_min}-min bins): chi2/dof = {chi2:.1f}/{dof} = "
          f"{chi2 / max(dof, 1):.2f}, p = {p:.3g}")
    if p < 0.01:
        print("  -> rate varies more than Poisson noise allows (setup change, noise, pressure?)")
    else:
        print("  -> consistent with a constant rate")
    if expected.min() < 5:
        print("  (note: some bins expect < 5 counts; use longer bins for a reliable chi2)")

    # pulls: deviation of each bin from the mean in units of its expected sigma
    pulls = (counts.values - expected) / np.sqrt(expected)
    bin_h = bin_min / 60
    sigma_bin = np.sqrt(r_mean * bin_h) / bin_h     # expected 1-sigma of a full bin [1/h]

    fig, (ax, axp) = plt.subplots(2, 1, figsize=(12, 6), sharex=True,
                                  gridspec_kw=dict(height_ratios=[3, 1], hspace=0.05))
    ax.axhspan(r_mean - sigma_bin, r_mean + sigma_bin, color="grey", alpha=0.15,
               label="expected ±1σ per bin")
    ax.axhline(r_mean, color="grey", ls="--", lw=1, label=f"mean {r_mean:.1f} /h")
    ax.errorbar(rate.index, rate.values, yerr=err.values, fmt="o", ms=3, capsize=2,
                label="data (±1σ Poisson)")
    ax.set_ylabel("Count rate [1/h]")
    ax.set_title(f"Muon count rate, {bin_min}-min bins ({label})")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 0.55), fontsize=9, frameon=False)

    stats = (f"N = {len(good)}\nT = {T_h:.2f} h\n"
             f"R = {r['rate']:.1f} ± {r['rate_err']:.1f} /h ({1 / np.sqrt(len(good)):.1%})\n"
             f"$\\chi^2$/dof = {chi2:.1f}/{dof} = {chi2 / max(dof, 1):.2f}\np = {p:.3g}")
    ax.text(1.02, 1.0, stats, transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))

    colors = np.where(np.abs(pulls) > 3, "red", np.where(np.abs(pulls) > 2, "orange", "C0"))
    axp.bar(rate.index, pulls, width=pd.Timedelta(minutes=bin_min) * 0.8, color=colors)
    for y in (-2, 2):
        axp.axhline(y, color="orange", ls=":", lw=1)
    axp.axhline(0, color="grey", lw=0.8)
    axp.set_ylabel("Pull [σ]")
    axp.set_xlabel("Local time (Europe/Zurich)")
    axp.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.subplots_adjust(left=0.07, right=0.78, top=0.94, bottom=0.12)
    suffix = filter_suffix(bursts, exclude, pileup)
    out = output_file(f"{Path(path).name}_rate_{bin_min}min_{suffix}.png")   # output folder (local.yaml)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("Plot saved:", out)
    if intervals:
        plot_intervals(good, r["rate"], path, label, suffix)


# defaults, used when you press Run in VS Code (no arguments)
DEFAULT_FILE = "timestamps_27_05_2024.bin.bak2"   # looked for in raw_data (config/local.yaml)
DEFAULT_BIN_MIN = 60
DEFAULT_BURSTS = False    # True = remove bursts (many events within ~1 s) when pressing Run
DEFAULT_NOISE100 = False  # True = remove the periodic 100 ms noise when pressing Run
DEFAULT_EXCLUDE = False   # True = drop EXCLUDE windows when pressing Run
DEFAULT_INTERVALS = True # True = also save the interval histogram when pressing Run


def parse_args(argv):
    import argparse
    ap = argparse.ArgumentParser(description="Plot the muon count rate of a timestamp file.")
    ap.add_argument("file", nargs="?", default=DEFAULT_FILE,
                    help="file name in raw_data, or a full path")
    ap.add_argument("bin_min", nargs="?", type=int, default=DEFAULT_BIN_MIN,
                    help="bin width in minutes")
    # note: internally "pileup" = bursts, "bursts" = 100 ms noise
    ap.add_argument("--bursts", dest="pileup", action="store_true", default=DEFAULT_BURSTS,
                    help="remove bursts (many events within ~1 s)")
    ap.add_argument("--noise100", dest="bursts", action="store_true", default=DEFAULT_NOISE100,
                    help="remove the periodic ~100 ms noise pattern")
    ap.add_argument("--exclude", action="store_true", default=DEFAULT_EXCLUDE,
                    help="drop the EXCLUDE time windows")
    ap.add_argument("--filter", action="store_true",
                    help="--bursts, --noise100 and --exclude together")
    ap.add_argument("--intervals", action="store_true", default=DEFAULT_INTERVALS,
                    help="also save a histogram of the time between events")
    a = ap.parse_args(argv)
    if a.filter:
        a.pileup = a.bursts = a.exclude = True
    return a


if __name__ == "__main__":
    a = parse_args(sys.argv[1:])
    main(str(data_file(a.file)), a.bin_min, a.bursts, a.exclude, a.intervals, a.pileup)
