"""Are two suep-run pickles identical, bin for bin?

    python scripts/compare_pickles.py <a.pkl> <b.pkl>

Compares every histogram's values and variances (flow bins included) and the
cutflow, and lists up to 15 histograms that differ.  The exit status is 0 only
if nothing differs.

Used to check that an overlay run is repeatable: the same sample rerun into
the same run directory (same frozen pairs) must give identical pickles, and a
new run directory (new seed, new pairs) must not (docs/overlay.md).
"""

import argparse
import pickle
import sys

import numpy as np

SHOWN = 15


def load(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def differing_histograms(a, b):
    """Names of the histograms of *a* that *b* lacks or fills differently."""
    differ = []
    for name, hist_a in a["histograms"].items():
        hist_b = b["histograms"].get(name)
        same = hist_b is not None and (
            np.array_equal(hist_a.values(flow=True), hist_b.values(flow=True))
            and np.array_equal(hist_a.variances(flow=True), hist_b.variances(flow=True)))
        if not same:
            differ.append(name)
    return differ


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", help="first pickle")
    parser.add_argument("b", help="second pickle")
    args = parser.parse_args()

    a, b = load(args.a), load(args.b)
    differ = differing_histograms(a, b)
    only_in_b = sorted(set(b["histograms"]) - set(a["histograms"]))
    same_cutflow = a["cutflow"] == b["cutflow"]
    print(f"{len(a['histograms'])} histograms, {len(differ)} differ, "
          f"{len(only_in_b)} only in the second; cutflow identical: {same_cutflow}")
    for name in (differ + only_in_b)[:SHOWN]:
        print("  differs:", name)
    return 0 if not differ and not only_in_b and same_cutflow else 1


if __name__ == "__main__":
    sys.exit(main())
