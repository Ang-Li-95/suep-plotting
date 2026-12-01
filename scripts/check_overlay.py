"""Event-level checks of a ZeroBias overlay run, on whole MC files.

    python scripts/check_overlay.py <run_dir> <sample> [-n N] [-c configs/<set>]

*run_dir* is a ``suep-run`` / ``suep-submit`` output of a set whose
``overlay.yaml`` adds ZeroBias (e.g. ``configs/configs_mds_src_bkg_zb``); its
frozen plans in ``<run_dir>/overlay/`` (``suep-overlay-plan``) give the pairs.  The config set is read
from ``run_info.json`` unless ``-c`` names it.  For each of the sample's first
N MC files (in plan order) the overlay is applied to every event, and this
checks:

* per event and system: merged rechits = kept simulated + kept ZeroBias, and
  the ``fromZeroBias`` flags count the ZeroBias ones;
* no ZeroBias (run, luminosityBlock, event) is used twice, within a file or
  across the N files;
* how many partners are flagged ``reused`` (expected 0 unless the sample has
  more events than the pool certifies).

It prints, per file and system, the mean rechits per event of the simulated
input and kept part, the ZeroBias input and kept part (after DataClean), and
the merged collection, plus which runs (in thousands) the partners come from.
The exit status is 1 if a merge is inconsistent or a ZeroBias event repeats.

It reads whole MC and ZeroBias files over xrootd: run it on a compute node,
with the grid proxy in ``X509_USER_PROXY`` (docs/overlay.md).
"""

import argparse
import sys
from collections import Counter

import awkward as ak
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory

from suep_plot.cli import read_run_info
from suep_plot.configset import load_config_set
from suep_plot.overlay import overlay_for_run
from suep_plot.overlay_pool import load_sample_plan, plan_dir

SYSTEMS = ("cscRechits", "dtRecHits", "rpcRecHits")


def config_dir_of(run_dir, config_dir):
    """The config set to use: *config_dir*, else the one run_info.json names."""
    if config_dir:
        return config_dir
    info = read_run_info(run_dir)
    if info is None:
        sys.exit(f"{run_dir} has no run_info.json; pass -c configs/<set>")
    return info["config_dir"]


def check_file(overlay, sample, mc_file):
    """Apply the overlay to all of *mc_file*; print its numbers.

    Returns the partners' (run, lumi, event) and whether every merge adds up.
    """
    events = NanoEventsFactory.from_root({mc_file: "Events"}, mode="virtual",
                                         schemaclass=NanoAODSchema).events()
    n_events = len(events)
    events = overlay.apply(events, sample, mc_file, 0, n_events)
    consistent = True
    for name in SYSTEMS:
        mc, zb, merged = events[name + "MC"], events[name + "ZB"], events[name]
        kept_mc = ak.sum(mc.cleanKeep, axis=1)
        kept_zb = ak.sum(zb.dataCleanKeep, axis=1)
        adds_up = bool(ak.all(ak.num(merged) == kept_mc + kept_zb)
                       and ak.all(ak.sum(merged.fromZeroBias, axis=1) == kept_zb))
        consistent &= adds_up
        print(f"  {name:11s} MC in {ak.mean(ak.num(mc)):7.2f} kept {ak.mean(kept_mc):6.2f} | "
              f"ZB in {ak.mean(ak.num(zb)):6.2f} kept {ak.mean(kept_zb):6.2f} | "
              f"merged {ak.mean(ak.num(merged)):6.2f} | adds up: {adds_up}")
    partner = events.overlay
    ids = list(zip(partner.run.tolist(), partner.luminosityBlock.tolist(),
                   partner.event.tolist()))
    runs = Counter(run // 1000 for run in partner.run.tolist())
    print(f"  {n_events} events: partners distinct {len(set(ids))}, "
          f"reused {int(ak.sum(partner.reused))}, runs (x1000) {dict(sorted(runs.items()))}")
    return ids, consistent


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", help="the overlay run's output directory")
    parser.add_argument("sample", help="a simulated sample of the run")
    parser.add_argument("-n", "--files", type=int, default=1,
                        help="how many of the sample's MC files to check (default 1)")
    parser.add_argument("-c", "--config", default=None,
                        help="the config set (default: from run_info.json)")
    args = parser.parse_args()

    cs = load_config_set(config_dir_of(args.run_dir, args.config))
    overlay = overlay_for_run(cs, args.run_dir)
    if overlay is None or overlay.config.zerobias is None:
        sys.exit(f"{cs.config_dir} adds no ZeroBias (overlay.yaml add_zerobias); nothing to check")
    plan = load_sample_plan(plan_dir(args.run_dir), args.sample)

    used = Counter()
    inconsistent = 0
    for mc_file in plan.mc_files[:args.files]:
        start, length = plan.range_of(mc_file)
        print(f"{mc_file.rsplit('/', 1)[1]}: ZeroBias stream events "
              f"[{start:,}, {start + length:,}) of sample '{args.sample}'")
        ids, consistent = check_file(overlay, args.sample, mc_file)
        used.update(ids)
        inconsistent += not consistent
    repeats = sum(1 for count in used.values() if count > 1)
    print(f"\nZeroBias events used more than once across the {args.files} file(s): {repeats}")
    print(f"files with an inconsistent merge: {inconsistent}")
    return 1 if repeats or inconsistent else 0


if __name__ == "__main__":
    sys.exit(main())
