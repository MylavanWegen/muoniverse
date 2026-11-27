"""Plot the count rate of several runs in one figure, each with its mean rate.

Usage:  python plot_runs.py file1.bin file2.bin [...] [--bin 10] [--bursts] [--noise100] [--exclude] [--filter]
        By default the RAW data is plotted (no filtering at all).
        A plain file name is looked up in the raw_data folder from config/local.yaml.
        (without file arguments, DEFAULT_FILES below are used, e.g. VS Code Run button)

The plot is saved in the output folder (paths.output in config/local.yaml).
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so scripts/config.py is found
from config import data_file, output_file
from muon_rate import analyse, filter_label, filter_suffix, EXCLUDE

# ── defaults for the VS Code Run button ──
DEFAULT_FILES = ["timestamps_empty.bin", "timestamps_full.bin"]
DEFAULT_BIN_MIN = 10

TZ = "Europe/Zurich"


def binned_rate(r, bin_min, exclude):
    """Counts per bin divided by the live time of the bin -> rate [1/h] and ±1σ."""
    t, good = r["t"], r["good"]
    times = pd.to_datetime(good, unit="ms", utc=True).tz_convert(TZ)
    counts = pd.Series(1, index=times).resample(f"{bin_min}min").sum()
    lo = counts.index
    hi = lo + pd.Timedelta(minutes=bin_min)
    start = pd.to_datetime(t[0], unit="ms", utc=True).tz_convert(TZ)
    end = pd.to_datetime(t[-1], unit="ms", utc=True).tz_convert(TZ)

    def overlap_h(a, b):
        return np.asarray(np.clip((np.minimum(hi, b) - np.maximum(lo, a)).total_seconds(),
                                  0, None)) / 3600

    live = overlap_h(start, end)
    if exclude:
        for a, b in EXCLUDE:
            live = live - overlap_h(pd.Timestamp(a, tz=TZ), pd.Timestamp(b, tz=TZ))
    keep = live > 0.25 * bin_min / 60
    c, L = counts.values[keep], live[keep]
    return lo[keep], c / L, np.sqrt(c) / L, start, end


def main(files, bin_min=10, bursts=False, exclude=False, pileup=False):
    label = filter_label(bursts, exclude, pileup)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, f in enumerate(files):
        path = str(data_file(f))
        r = analyse(path, bursts, exclude, pileup)
        x, rate, err, start, end = binned_rate(r, bin_min, exclude)
        col = f"C{i}"
        name = Path(path).name
        ax.errorbar(x, rate, yerr=err, fmt="o", ms=3, capsize=2, color=col, label=name)
        ax.hlines(r["rate"], start, end, colors=col, linestyles="--", lw=1.5,
                  label=f"mean {r['rate']:.0f} ± {r['rate_err']:.0f} /h")
        print(f"{name}: mean {r['rate']:.1f} ± {r['rate_err']:.1f} /h  "
              f"(N = {r['N']}, T = {r['T_h']:.2f} h)")

    ax.set_ylabel("Count rate [1/h]")
    ax.set_xlabel("Local time (Europe/Zurich)")
    ax.set_title(f"Muon count rate, {bin_min}-min bins ({label})")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=False)
    fig.autofmt_xdate()
    fig.subplots_adjust(left=0.07, right=0.78, top=0.92, bottom=0.15)

    suffix = filter_suffix(bursts, exclude, pileup)
    stems = "_vs_".join(Path(f).stem for f in files)
    out = output_file(f"{stems}_{bin_min}min_{suffix}.png")   # output folder (local.yaml)
    fig.savefig(out, dpi=130)
    print("Plot saved:", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot several runs with their mean rates.")
    ap.add_argument("files", nargs="*", default=DEFAULT_FILES)
    ap.add_argument("--bin", type=int, default=DEFAULT_BIN_MIN, help="bin width in minutes")
    ap.add_argument("--bursts", dest="pileup", action="store_true",
                    help="remove bursts (many events within ~1 s)")
    ap.add_argument("--noise100", dest="bursts", action="store_true",
                    help="remove the periodic ~100 ms noise pattern")
    ap.add_argument("--exclude", action="store_true", help="drop EXCLUDE windows")
    ap.add_argument("--filter", action="store_true", help="all three of the above")
    a = ap.parse_args()
    if a.filter:
        a.pileup = a.bursts = a.exclude = True
    main(a.files, a.bin, a.bursts, a.exclude, a.pileup)
