#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Calibrate two or more TR 38.901 channel model implementations against each other.

Reads the CSV files written by three-gpp-channel-calibration-example and, for
every channel-condition class, compares the distribution of each per-link
parameter with the two-sample Kolmogorov-Smirnov statistic. Two implementations
of the model draw different realizations from different random streams, so the
comparison is between distributions rather than between individual links.

The statistic is the largest gap between the two empirical distributions, so it
runs from 0 (identical) to 1 (disjoint). Values of a few hundredths are the
sampling noise of a few thousand links; a parameter that stands out from the
others is the one to look at.

    ./three-gpp-channel-calibration.py cpu.csv gpu.csv [more.csv ...]

The first file is the reference every other one is compared against.
"""

import argparse
import csv
import itertools
import math
import sys
from collections import defaultdict

PARAMS = [
    "DS_ns",
    "K",
    "ASD",
    "ASA",
    "ZSD",
    "ZSA",
    "nCluster",
    "dominant",
    "rmsDelay_ns",
    "meanXpr",
]
CLASS_NAMES = {
    "L": "outdoor LOS",
    "Li": "indoor LOS",
    "N": "outdoor NLOS",
    "Ni": "indoor NLOS",
}


def read(path):
    """Group one CSV by condition class, as {class: {param: [values]}}."""
    out = defaultdict(lambda: defaultdict(list))
    label = path
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            label = row.get("model", path)
            for p in PARAMS:
                if row.get(p) not in (None, ""):
                    out[row["cond"]][p].append(float(row[p]))
    return label, out


def ks(a, b):
    """Two-sample Kolmogorov-Smirnov statistic, without a SciPy dependency."""
    if not a or not b:
        return None
    a, b = sorted(a), sorted(b)
    na, nb = len(a), len(b)
    i = j = 0
    d = 0.0
    # Both empirical distributions must be advanced past a value that occurs in
    # either sample before the gap between them is read, otherwise a parameter
    # with many repeated values (a cluster count, a K-factor that is zero for
    # every NLOS link) reports a gap that is an artefact of the tie.
    while i < na and j < nb:
        x = min(a[i], b[j])
        while i < na and a[i] == x:
            i += 1
        while j < nb and b[j] == x:
            j += 1
        d = max(d, abs(i / na - j / nb))
    return d


def critical(na, nb, alpha=0.05):
    """Value the statistic exceeds by chance with probability alpha."""
    c = {0.10: 1.22, 0.05: 1.36, 0.01: 1.63}[alpha]
    return c * math.sqrt((na + nb) / (na * nb))


def median(values):
    s = sorted(values)
    n = len(s)
    return float("nan") if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def compare(ref_label, ref, other_label, other, threshold, min_samples):
    print(f"\n{ref_label}\n  vs {other_label}")
    print(
        f"  {'class':<13}{'parameter':<12}{'n_ref':>7}{'n':>7}"
        f"{'median_ref':>12}{'median':>10}{'KS':>7}{'crit':>7}"
    )
    worst = 0.0
    flagged = []
    for cond in sorted(set(ref) & set(other)):
        for p in PARAMS:
            xa, xb = ref[cond].get(p, []), other[cond].get(p, [])
            if len(xa) < min_samples or len(xb) < min_samples:
                continue
            d = ks(xa, xb)
            crit = critical(len(xa), len(xb))
            worst = max(worst, d)
            mark = "  <--" if d > max(threshold, crit) else ""
            if mark:
                flagged.append((CLASS_NAMES.get(cond, cond), p, d))
            print(
                f"  {CLASS_NAMES.get(cond, cond):<13}{p:<12}{len(xa):>7}{len(xb):>7}"
                f"{median(xa):>12.4g}{median(xb):>10.4g}{d:>7.3f}{crit:>7.3f}{mark}"
            )
    print(f"  worst KS {worst:.3f}, {len(flagged)} parameter(s) beyond the threshold")
    return worst, flagged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", help="CSV files; the first is the reference")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.15,
        help="flag a parameter whose statistic exceeds this and the critical value",
    )
    parser.add_argument(
        "--min-samples", type=int, default=50, help="skip a class with fewer links than this"
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="compare every pair of files, not only against the first",
    )
    args = parser.parse_args()

    data = [read(p) for p in args.csv]
    if len(data) < 2:
        parser.error("give at least two CSV files")

    pairs = (
        itertools.combinations(range(len(data)), 2)
        if args.all_pairs
        else [(0, i) for i in range(1, len(data))]
    )

    summary = []
    for i, j in pairs:
        worst, flagged = compare(
            data[i][0], data[i][1], data[j][0], data[j][1], args.threshold, args.min_samples
        )
        summary.append((data[i][0], data[j][0], worst, flagged))

    print("\nsummary")
    for a, b, worst, flagged in summary:
        note = ", ".join(f"{c}/{p}" for c, p, _ in flagged) if flagged else "all within threshold"
        print(f"  {a} vs {b}: worst KS {worst:.3f} ({note})")
    return 1 if any(f for _, _, _, f in summary) else 0


if __name__ == "__main__":
    sys.exit(main())
