"""Overlay the total background of two processings of the same samples.

    python scripts/compare_bkg_total.py <run_a> <run_b> <dest> [label_a] [label_b] \\
        [--lumi 109.95] [--yields] [-s SAMPLE ...]

Made for "background as simulated" (run_a: configs_src_bkg_nooverlay_ca)
against "background + MC cleaning + ZeroBias overlay" (run_b: the read of the
cluster ntuples, configs_src_bkg_zb_ca_ntuple_v1), but any two runs of the
same background samples work.

In each run every sample enters with weight xs * lumi * 1000 / sumw, the
--lumi scaling of suep-plot, so the HT / jet bins and the processes add up as
they would in data.  One figure per 1D histogram the two runs share: both
totals at unit area on the main panel (the legend quotes each total's yield
for --lumi), and their ratio b/a underneath, with the statistical
uncertainties of the two runs added as if they were independent.  With
--yields the main panel shows the totals themselves, as events (per-event
histograms) or clusters (per-cluster ones) for --lumi, and the ratio is that
of the yields.

ranking.txt orders the histograms by how much the shape changed (the
total-variation distance, 0 = identical, 1 = disjoint) and lists the yield
ratio b/a next to it; the HTML gallery follows the same order, with or
without --yields, so the two galleries line up.  Per-event
variables that the overlay does not touch (MET, leading jet pT) should come
out at distance 0 and yield ratio 1: a check that both runs saw the same
events with the same normalization.

Both runs must hold the same samples, with the same cross sections: a sample
missing from one side would change its mixture silently, so the script stops.
-s restricts both runs to the samples named.
"""
import argparse
import os
import re
import sys

import mplhep as hep
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_style as style  # noqa: E402
from compare_sig_bkg import xs_weighted_sum  # noqa: E402

# The integrated luminosity of the earlier background galleries
# (merged_lumi109p95.root): it scales the yields quoted in the legend, and with
# --yields the curves.
DEFAULT_LUMI_FB = 109.95
# A curve whose smallest non-zero bin is below this fraction of its largest is
# drawn on a log axis (compare_eps.py's rule).
LOG_Y_MIN_OVER_MAX = 1e-2
# Visible characters per line of the legend title.  The region · cut
# annotations reach ~170 characters; on one line they run past the axes over
# the y-axis label and widen the saved figure.
TITLE_LINE_CHARS = 45
# Fraction of the main panel's height kept free of data for the legend: a
# margin, plus one share per line of its title and per entry.
LEGEND_MARGIN_FRACTION = 0.09
TITLE_LINE_FRACTION = 0.04
ENTRY_FRACTION = 0.065
# The ratio panel is linear while every non-zero ratio is within
# [1/RATIO_LINEAR_MAX, RATIO_LINEAR_MAX], logarithmic otherwise.
RATIO_LINEAR_MAX = 5.0
# Runs over the same files agree in sumw to float64 rounding (the genWeight sum
# is float64 since 2026-12-11).
SAME_SUMW_RTOL = 1e-9


def main(argv=None):
    args = parse_args(argv)
    label_a = args.label_a or os.path.basename(os.path.normpath(args.run_a))
    label_b = args.label_b or os.path.basename(os.path.normpath(args.run_b))

    run_a = style.load_samples(args.run_a, args.samples)
    run_b = style.load_samples(args.run_b, args.samples)
    samples = check_same_samples(run_a, run_b, label_a, label_b)
    sample_defs = {s: run_a[s]["samples"][s] for s in samples}
    hist_defs = run_a[samples[0]].get("hist_defs", {})
    print(f"{len(samples)} samples, weight xs * {args.lumi} /fb * 1000 / sumw: "
          f"{', '.join(samples)}")

    scores = {}
    for name in shared_1d_histograms(run_a, run_b, samples):
        hist_cfg = hist_defs.get(name, {})
        total_a = xs_weighted_sum(run_a, samples, name, hist_cfg, sample_defs)
        total_b = xs_weighted_sum(run_b, samples, name, hist_cfg, sample_defs)
        if total_a is None or total_b is None:
            continue
        lumi_scale = args.lumi * 1000.0
        drawn = draw(total_a * lumi_scale, total_b * lumi_scale, name, hist_cfg,
                     label_a, label_b, args.lumi, args.dest, yields=args.yields)
        if drawn is not None:
            scores[name] = drawn

    ranked = sorted(scores.items(), key=lambda kv: -kv[1]["distance"])
    write_ranking(args.dest, ranked, label_a, label_b)
    drawn_as = (f"Yields for {args.lumi:g} /fb" if args.yields else "Unit-area normalized")
    gallery = style.write_gallery(
        args.dest, f"Total background: {label_a} vs {label_b}",
        f"{drawn_as}, xs-weighted sum of every sample; ratio = "
        f"{label_b} / {label_a}; sorted by shape change (most changed first).",
        [(name, s["distance"]) for name, s in ranked], "shape dist")
    print(f"{len(ranked)} comparisons -> {gallery}")
    for name, s in ranked[:10]:
        print(f"    {s['distance']:6.3f}  yield b/a {s['yield_ratio']:7.3f}  {name}")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_a", help="first output directory (the reference, ratio denominator)")
    p.add_argument("run_b", help="second output directory")
    p.add_argument("dest", help="directory for the comparison figures")
    p.add_argument("label_a", nargs="?", default=None,
                   help="legend label of run_a (default: its directory name)")
    p.add_argument("label_b", nargs="?", default=None,
                   help="legend label of run_b (default: its directory name)")
    p.add_argument("--lumi", type=float, default=DEFAULT_LUMI_FB,
                   help="luminosity [/fb] for the yields in the legend "
                        f"(default: {DEFAULT_LUMI_FB})")
    p.add_argument("--yields", action="store_true",
                   help="draw the totals as yields for --lumi instead of at unit area")
    p.add_argument("-s", "--samples", nargs="+", default=None,
                   help="use only these samples in both runs (default: all)")
    return p.parse_args(argv)


def check_same_samples(run_a, run_b, label_a, label_b) -> list[str]:
    """The samples of both runs, after checking that they agree."""
    only_a, only_b = sorted(set(run_a) - set(run_b)), sorted(set(run_b) - set(run_a))
    if only_a or only_b:
        raise SystemExit(f"the runs hold different samples: only in {label_a}: "
                         f"{only_a or '-'}; only in {label_b}: {only_b or '-'} "
                         "(restrict both with -s)")
    if not run_a:
        raise SystemExit("no samples to compare")
    samples = sorted(run_a)
    for s in samples:
        xs_a, xs_b = run_a[s]["samples"][s].get("xs"), run_b[s]["samples"][s].get("xs")
        if xs_a is None or xs_a != xs_b:
            raise SystemExit(f"{s}: cross section {xs_a} in {label_a}, {xs_b} in {label_b}")
        for label, run in ((label_a, run_a), (label_b, run_b)):
            if not run[s].get("sumw", {}).get(s):
                raise SystemExit(f"{s}: no sumw in {label}")
        sumw_a, sumw_b = run_a[s]["sumw"][s], run_b[s]["sumw"][s]
        if not np.isclose(sumw_a, sumw_b, rtol=SAME_SUMW_RTOL, atol=0.0):
            # Not fatal: each run is normalized by its own sumw.  But the two
            # did not read the same files, so the comparison is not paired.
            print(f"WARNING {s}: sumw {sumw_a:.10g} in {label_a}, {sumw_b:.10g} in "
                  f"{label_b}: the runs did not read the same events")
    return samples


def shared_1d_histograms(run_a, run_b, samples) -> list[str]:
    """Names of the histograms every sample of both runs has, 2D ones left out."""
    names = None
    for run in (run_a, run_b):
        for s in samples:
            have = set(run[s]["histograms"])
            names = have if names is None else names & have
    first = run_a[samples[0]]["histograms"]
    return sorted(n for n in names if not style.is_2d_hist(first[n]))


def draw(total_a, total_b, name, hist_cfg, label_a, label_b, lumi, dest, yields=False):
    """One figure; returns {distance, yield_ratio, yield_a, yield_b}, or None if
    a total is empty.  The curves are the unit-area shapes, or with *yields* the
    totals themselves; the distance is that of the shapes either way."""
    yield_a, yield_b = total_a.sum().value, total_b.sum().value
    shape_a, shape_b = style.normalized(total_a), style.normalized(total_b)
    if shape_a is None or shape_b is None:
        return None
    curve_a, curve_b = (total_a, total_b) if yields else (shape_a, shape_b)

    fig, ax, rax = style.figure(ratio=True)
    colors = style.palette()
    for curve, label, total_yield, color in ((curve_a, label_a, yield_a, colors[0]),
                                             (curve_b, label_b, yield_b, colors[1])):
        hep.histplot(curve, ax=ax, histtype="step", linewidth=2, color=color,
                     label=f"{label}  ({total_yield:.3g})", yerr=np.sqrt(curve.variances()))
    ax.set_ylabel(y_label(hist_cfg, yields))
    ax.set_xlabel("")  # the shared x-axis is labelled on the ratio panel only
    if hist_cfg.get("log_x"):
        ax.set_xscale("log")
    # As in suep-plot, the region and cut go into the legend title.  The
    # luminosity goes there too: next to "Simulation Preliminary" it overlaps.
    title_lines = annotation_lines(hist_cfg.get("annotation", ""))
    title_lines.append(f"(yield for {lumi:g} fb$^{{-1}}$)")
    legend_fraction = (LEGEND_MARGIN_FRACTION + TITLE_LINE_FRACTION * len(title_lines)
                       + ENTRY_FRACTION * 2)
    # The legend must clear the error bars too, not only the bin contents.
    highest = max((curve.values() + np.sqrt(curve.variances())).max()
                  for curve in (curve_a, curve_b))
    if has_wide_range(curve_a.values()) or has_wide_range(curve_b.values()):
        ax.set_yscale("log")
        lowest = ax.get_ylim()[0]
        decades = np.log10(highest / lowest)
        ax.set_ylim(lowest, highest * 10 ** (decades * legend_fraction / (1 - legend_fraction)))
    else:
        ax.set_ylim(0, highest / (1 - legend_fraction))
        # Yields reach ~1e7: plain tick labels would be eight digits long.
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useMathText=True)
    # Upper right, the band kept free above: "best" may pick a spot on the data.
    ax.legend(fontsize=style.LEGEND_FONTSIZE, loc="upper right",
              title="\n".join(title_lines), title_fontsize=16)
    style.cms_label(ax)

    draw_ratio(rax, curve_a, curve_b)
    rax.set_xlabel(style.x_label(hist_cfg, name))
    style.save(fig, dest, name)
    return {"distance": 0.5 * np.abs(shape_a.values() - shape_b.values()).sum(),
            "yield_ratio": yield_b / yield_a if yield_a > 0 else np.nan,
            "yield_a": yield_a, "yield_b": yield_b}


def y_label(hist_cfg: dict, yields: bool) -> str:
    if not yields:
        return "Normalized"
    # A per-object histogram has one entry per object; in the cluster-source
    # sets every per-object histogram is a cluster variable.
    return "Clusters" if hist_cfg.get("per_object") else "Events"


def annotation_lines(annotation: str, width: int = TITLE_LINE_CHARS) -> list[str]:
    """The annotation broken into lines of at most *width* visible characters
    (a longer piece keeps a line of its own): always after ' · ', between the
    region and the cut, and after ', ' where needed.  Separators inside $...$
    math, as in "$\\in [0, 2]$", are not break points."""
    pieces, start, in_math = [], 0, False
    for i, char in enumerate(annotation):
        if char == "$" and annotation[i - 1:i] != "\\":
            in_math = not in_math
        elif not in_math and char in ",·" and annotation[i + 1:i + 2] == " ":
            pieces.append(annotation[start:i + 1].strip())
            start = i + 2
    pieces.append(annotation[start:].strip())

    lines = []
    for piece in filter(None, pieces):
        joined = f"{lines[-1]} {piece}" if lines else piece
        if lines and not lines[-1].endswith("·") and visible_length(joined) <= width:
            lines[-1] = joined
        else:
            lines.append(piece)
    return lines


def visible_length(text: str) -> int:
    """Rough rendered width of mathtext in characters: a command such as
    \\langle counts as one, the markup $ { } ^ _ as none."""
    return len(re.sub(r"[${}^_]", "", re.sub(r"\\[A-Za-z]+", "x", text)))


def has_wide_range(values) -> bool:
    positive = values[values > 0]
    return positive.size > 0 and positive.min() / positive.max() < LOG_Y_MIN_OVER_MAX


def draw_ratio(rax, curve_a, curve_b):
    """b/a of the drawn curves (unit-area shapes or yields), with both runs'
    uncertainties added."""
    a, b = curve_a.values(), curve_b.values()
    var_a, var_b = curve_a.variances(), curve_b.variances()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(a > 0, b / a, np.nan)
        error = np.abs(ratio) * np.sqrt(var_a / a**2 + np.where(b > 0, var_b / b**2, 0.0))
    rax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8)
    rax.errorbar(curve_a.axes[0].centers, ratio, yerr=error, fmt="o",
                 color="black", markersize=5)
    rax.set_ylabel("Ratio", fontsize=14)
    nonzero = ratio[np.isfinite(ratio) & (ratio > 0)]
    if nonzero.size == 0:
        return
    # The overlay changes some bins by an order of magnitude or more: a linear
    # panel would hide them, so it switches to log when a ratio leaves the band.
    if nonzero.max() > RATIO_LINEAR_MAX or nonzero.min() < 1.0 / RATIO_LINEAR_MAX:
        rax.set_yscale("log")
        rax.set_ylim(min(nonzero.min(), 1.0) / 2, max(nonzero.max(), 1.0) * 2)
    else:
        rax.set_ylim(0, max(nonzero.max() * 1.15, 1.5))


def write_ranking(dest, ranked, label_a, label_b):
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "ranking.txt"), "w") as fh:
        fh.write(f"# a = {label_a}, b = {label_b}; shape distance 0 = identical, "
                 "1 = disjoint; yields for the legend's luminosity\n")
        fh.write(f"# {'dist':>7}  {'b/a yield':>9}  {'yield a':>10}  {'yield b':>10}  histogram\n")
        for name, s in ranked:
            fh.write(f"{s['distance']:9.4f}  {s['yield_ratio']:9.4f}  "
                     f"{s['yield_a']:10.4g}  {s['yield_b']:10.4g}  {name}\n")


if __name__ == "__main__":
    main()
