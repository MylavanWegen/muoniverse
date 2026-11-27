"""Compare the muon rate of two runs, e.g. reference (no snow) vs. measurement.

Usage:  python compare.py [file_1.bin] [file_2.bin] [--bursts] [--noise100] [--exclude] [--filter]
        (without arguments, FILE_1 / FILE_2 below are used, e.g. VS Code Run button)
        A plain file name is looked up in the raw_data folder from config/local.yaml.

By default both files are compared RAW (no filtering). The same flags as in
muon_rate.py switch filtering on for both files: --bursts (glitches with many
events within ~1 s), --noise100 (periodic 100 ms noise),
--exclude (EXCLUDE windows from muon_rate.py; they are dated, so they only
affect the file they fall into), --filter (all three).

Prints for each run: counts N, live time T, rate R = N/T ± sqrt(N)/T,
and for the pair: ratio R1/R2, difference R1-R2 and its significance.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so scripts/config.py is found
from config import data_file
from muon_rate import analyse, filter_label

# ── change these to compare different runs (VS Code Run button) ──
FILE_1 = "timestamps_run1.bin"   # e.g. measurement (with snow / absorber)
FILE_2 = "timestamps_run2.bin"   # e.g. reference (empty)


def compare(path1, path2, bursts=False, exclude=False, pileup=False):
    a = analyse(str(path1), bursts, exclude, pileup)
    b = analyse(str(path2), bursts, exclude, pileup)
    print(f"Filtering: {filter_label(bursts, exclude, pileup)}")

    for label, r in (("Run 1", a), ("Run 2", b)):
        print(f"{label}: {Path(r['path']).name}")
        print(f"   N = {r['N']},  T = {r['T_h']:.2f} h,  "
              f"R = {r['rate']:.2f} ± {r['rate_err']:.2f} /h  ({1 / np.sqrt(r['N']):.2%})")

    # Ratio (relative errors add in quadrature)
    ratio = a["rate"] / b["rate"]
    ratio_err = ratio * np.sqrt(1 / a["N"] + 1 / b["N"])

    # Difference and its significance
    diff = a["rate"] - b["rate"]
    diff_err = np.hypot(a["rate_err"], b["rate_err"])
    z = diff / diff_err
    p = 2 * norm.sf(abs(z))           # two-sided

    print()
    print(f"Ratio R1/R2      = {ratio:.4f} ± {ratio_err:.4f}  "
          f"({(ratio - 1) * 100:+.2f} ± {ratio_err * 100:.2f} %)")
    print(f"Difference R1-R2 = {diff:+.2f} ± {diff_err:.2f} /h  ->  {z:+.2f} sigma, p = {p:.3g}")
    if abs(z) >= 3:
        print("  -> significant difference (>= 3 sigma)")
    elif abs(z) >= 2:
        print("  -> hint of a difference (2-3 sigma), measure longer to confirm")
    else:
        print("  -> no significant difference (< 2 sigma)")

    # Time needed per run for a 3-sigma detection of a difference of this size
    if diff != 0:
        rel = abs(ratio - 1)
        n_needed = 2 * (3 / rel) ** 2           # counts per run, equal-length runs
        print(f"For 3 sigma on a {rel:.1%} effect: ~{n_needed:.0f} counts per run "
              f"(~{n_needed / b['rate']:.0f} h each at the run-2 rate)")
    return dict(ratio=ratio, ratio_err=ratio_err, diff=diff, diff_err=diff_err, z=z, p=p)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Compare the count rate of two runs.")
    ap.add_argument("file1", nargs="?", default=FILE_1)
    ap.add_argument("file2", nargs="?", default=FILE_2)
    ap.add_argument("--bursts", dest="pileup", action="store_true",
                    help="remove bursts (many events within ~1 s)")
    ap.add_argument("--noise100", dest="bursts", action="store_true",
                    help="remove the periodic ~100 ms noise pattern")
    ap.add_argument("--exclude", action="store_true", help="drop EXCLUDE windows")
    ap.add_argument("--filter", action="store_true", help="all three of the above")
    args = ap.parse_args()
    if args.filter:
        args.pileup = args.bursts = args.exclude = True
    compare(data_file(args.file1), data_file(args.file2), args.bursts, args.exclude, args.pileup)
