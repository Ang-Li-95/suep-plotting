# The ZeroBias overlay of the muon rechits

The 2024 background MC (Summer24 DRPremix) under-models the pileup and noise
in the muon chambers. The DY noise study (`Generation/DYNoiseStudy/`) measured
the simulated addition to be 1.4x too small in CSC, 6.6x in DT and 5.4x in
RPC. The overlay fixes this at NanoAOD level, per simulated event:

1. **Clean.** Keep only the simulated CSC/DT/RPC rechits that look like the
   hard process.
2. **Pick.** Choose a certified 2024 ZeroBias event that passes the noise
   filters (`event_filters`), never the same one twice within a sample.
3. **DataClean** (optional). Drop that event's rechits near its own prompt
   jets and muons.
4. **Merge.** Add the remaining ZeroBias rechits to the kept simulated ones.

Everything else in the event stays simulated.

This page explains how to run the overlay and how to check a run, and records
what the checks gave. For the keys of `overlay.yaml` and the fields the events
then hold, see [configuration.md](configuration.md#overlayyaml). For why the
code is built this way, including the no-reuse pairing scheme, see
[design-notes.md](design-notes.md#the-zerobias-overlay-overlaypy-overlay_poolpy-propagationpy).

| config set | what it is |
|---|---|
| `configs_mds_src_bkg_zb` | `configs_mds_src_bkg` (QCD, W+jets, Z→νν, tt̄, every file) with the overlay. It fills the parent's histograms in the three trigger regions (`trig_met`, `trig_csc`, `trig_dt`) only: neither the untriggered `all` region nor the overlay's own validation region (its definitions stay in the set; see its `histograms.yaml`). |
| `configs_noise_cleaning` | Cleaning only (`add_zerobias: false`), on the DY noise study's own `premix_truth` events. It checks the cleaning against the study. |

---

## Running an overlay set

One step comes first: **the pairing plans**, made by `suep-overlay-plan`
(`python -m suep_plot.cli overlay-plan`, which works without reinstalling).
After that the commands are the usual ones (see [running.md](running.md)).
Every input is on `root://`, so the grid proxy is needed throughout.

```bash
OUT=/groups/<group>/<user>/suep_output
suep-config check configs/configs_mds_src_bkg_zb
srun --partition=c --time=02:00:00 --cpus-per-task=8 --mem=16000 \
    python -m suep_plot.cli overlay-plan -c configs/configs_mds_src_bkg_zb -o $OUT/src_bkg_zb --workers 32
suep-submit -c configs/configs_mds_src_bkg_zb -o $OUT/src_bkg_zb --files-per-job 50 --dry-run
suep-submit -c configs/configs_mds_src_bkg_zb -o $OUT/src_bkg_zb --files-per-job 50
suep-status -o $OUT/src_bkg_zb
suep-plot $OUT/src_bkg_zb
```

- **`suep-config check`** runs the overlay on each sample's preview events.
  It draws the partners from the first three files of the pool's first
  directory, and writes nothing.
- **`suep-overlay-plan`** writes the pairing plans into
  `$OUT/src_bkg_zb/overlay/`:
  - `pool.json`: the ZeroBias files, how many events of each the lumi mask
    certifies and pass the `event_filters` flags, the run's seed, the lumi
    mask and the flags;
  - one `<sample>.json` per simulated sample: its MC files with their
    entries, and each one's range of ZeroBias events.

  To size the ranges it opens every ZeroBias file (31,280 on 2026-11-24) and every MC file
  once, so it runs on a compute node, in `--workers` processes. The counts are
  cached in `~/.cache/suep-plotting/overlay/` (`--cache-dir`), so a later run
  directory only opens files it has not seen. `-s` plans some samples,
  `--file-range` some files of each (a test run).
- **`suep-run` and `suep-submit` only read the plans.** Without them, or for
  an MC file they do not list, they stop and say so. So do the array tasks.
- **A run directory fixes the pairs.** Resubmitted tasks and reruns into the
  same directory get the same partners, bit for bit. A new directory draws a
  new seed from the clock and pairs differently.
- **The plans are never remade.** Running `suep-overlay-plan` again keeps
  the existing ones (it only adds samples that have none). An MC file that
  is not in its sample's plan is refused: for example after more CRAB output
  landed and the file list grew. Such a dataset needs a new output directory.
- **Task size:** measure one file first (next section).
  - The overlay reads the ZeroBias files of each MC file whole: the rechit,
    Jet, Muon and event-id branches, about 200 MB in memory per file.
  - A one-file `qcd_ht400to600` run (13,368 events, clustering on, 4 workers)
    took 40–52 s, i.e. 250–330 events/s.
  - One submission is one Slurm array of at most 3,001 tasks. With every
    file (~145k for the 21 background samples) that needs
    `--files-per-job 49` or more.

### Properties of the pairing

- **Every MC event of a sample gets its own ZeroBias event.**
  - Per sample, the pool files are shuffled and read one after the other,
    each file's certified events in a shuffled order. That makes one stream
    of every certified ZeroBias event, each once.
  - The MC files take consecutive, disjoint pieces of the stream, each as
    long as the file has entries. A ZeroBias file at the border of two
    pieces gives some of its events to each.
  - A sample can use the whole pool: the largest background samples have
    about 0.43–0.5 billion events, against 0.61 billion certified
    ZeroBias events.
- **The partners of one MC file come from one to a few runs.**
  - A ZeroBias file holds about 18.5k certified events on average (by era,
    from ~9k in I-v1 and I-v2 to ~28k in D and E), and an MC file 3k–57k
    events.
  - So an MC file's piece covers one to four consecutive files of the
    stream, i.e. one to four runs.
  - The events inside a ZeroBias file are shuffled, so its lumi sections are
    mixed, but its run conditions and pileup are shared by every MC event
    paired with it.
  - Across a sample the pieces cover a random selection of the pool, so the
    eras enter in proportion to their certified events.
  - A single MC file, or a selection dominated by a few, therefore sees only
    one or a few runs.
- **Two samples may share ZeroBias events.** "Never twice" holds within a
  sample: each sample gets its own shuffle of the pool.
- **Running out is flagged.** Only a sample with more events than the pool
  certifies runs out. Its MC files then get pieces shortened in the same
  proportion, which wrap around, and `suep-overlay-plan` warns. Events with a
  reused partner have `events.overlay.reused`, the cutflow counts them as
  `overlay_zb_reused`, and the run prints a warning.

---

## Checking an overlay

Run both checks on a compute node; reading whole files over xrootd is too
heavy for the login node. The helper scripts take their arguments from the
run directory.

### 1. The cleaning reproduces the DY noise study

`configs_noise_cleaning` cleans the study's own `premix_truth` events, which
know the true origin of every rechit (hard process, pileup or noise). It then
fills the same efficiency (kept hard / hard) and purity (kept hard / kept) the
study computed. The full input is 45 files, 6,075 events, under a minute on 4
workers.

```bash
suep-run -c configs/configs_noise_cleaning -o $OUT/noise_cleaning --workers 4   # in an sbatch/srun job
python scripts/compare_cleaning.py $OUT/noise_cleaning
suep-plot $OUT/noise_cleaning
```

`compare_cleaning.py` prints each sample's events and, per system, the
efficiency, the purity and the kept non-hard rechits per event. Next to them
it prints the values the study's `plot_matching_performance.py` logged
(`$SCRATCHDIR/DYNoiseStudy/matching_perf/slurm3.log`). The exit status is 1 on
any difference.

**Result, 2026-11-19 (job 1837542):** 0 differences.

| sample | events | CSC eff / purity / non-hard per event | DT | RPC |
|---|---|---|---|---|
| DY | 2000 | 0.9673 / 0.9281 / 1.703 | 0.9944 / 0.9770 / 0.551 | 0.9916 / 0.9854 / 0.061 |
| tt̄ | 2000 | 0.8979 / 0.8600 / 2.014 | 0.9441 / 0.9037 / 1.758 | 0.9394 / 0.9429 / 0.164 |
| QCD | 2075 | 0.8479 / 0.8521 / 1.797 | 0.7966 / 0.7859 / 1.752 | 0.8048 / 0.8906 / 0.134 |

All 27 numbers equal the study's to its printed precision. The efficiency
and purity figures vs eta, phi, r and |z| match the study's
`matching_performance` plots. Outputs:
`/groups/hephy/cms/ang.li/suep_output/noise_cleaning_repro` and
`suep_plots/noise_cleaning_repro`.

These histograms are filled with unit weights, through the reweight
`1/genWeight` in the set's `reweights.yaml`: the study counts raw rechits, and
the `premix_truth` genWeights vary in sign and size.

### 2. One overlaid file: repeatable, distinct pairs, consistent merge

```bash
S=qcd_ht400to600
PLAN="python -m suep_plot.cli overlay-plan -c configs/configs_mds_src_bkg_zb -s $S --file-range 0:2 --workers 32"
$PLAN -o $OUT/zb_a
$PLAN -o $OUT/zb_b
suep-run -c configs/configs_mds_src_bkg_zb -s $S --file-range 0:1 --part 0 -o $OUT/zb_a --workers 4
cp $OUT/zb_a/$S.part0.pkl $SCRATCHDIR/zb_a_first.pkl
suep-run -c configs/configs_mds_src_bkg_zb -s $S --file-range 0:1 --part 0 -o $OUT/zb_a --workers 4 --force
python scripts/compare_pickles.py $SCRATCHDIR/zb_a_first.pkl $OUT/zb_a/$S.part0.pkl   # expect: 0 differ
suep-run -c configs/configs_mds_src_bkg_zb -s $S --file-range 0:1 --part 0 -o $OUT/zb_b --workers 4
python scripts/compare_pickles.py $OUT/zb_a/$S.part0.pkl $OUT/zb_b/$S.part0.pkl       # expect: many differ
python scripts/check_overlay.py $OUT/zb_a $S -n 2
suep-plot $OUT/zb_a -o <plots dir>
```

Copy the first pickle outside the run directory: `suep-plot` reports a
foreign pickle inside it.

**What each step checks:**

- **The rerun into `zb_a`** reuses the frozen plan, so the two pickles must
  be identical (histograms and cutflow).
- **`zb_b`** has a new seed (compare the `seed` in the two `overlay/pool.json`
  files), so most histograms must differ.
- **`check_overlay.py`** applies the overlay to the sample's first N MC files
  of the plan in full (here the two `--file-range 0:2` planned), even when
  the run processed one. It checks that:
  - in every event and system, merged = kept simulated + kept ZeroBias, and
    `fromZeroBias` counts the ZeroBias ones;
  - no ZeroBias (run, lumi, event) repeats, within or across the files;
  - no partner is `reused`.

  It prints the mean rechits per event at each stage and the partners' runs.
  The exit status is 1 on a failed check.
- **The `overlay` region**, when the set fills it (it was removed for the
  full background run on 2026-11-24; `histograms.yaml` says how to bring it
  back), shows:
  - the simulated kept and dropped rechits, the ZeroBias rechits and the ones
    DataClean dropped, and the merged count, per system;
  - the partners' run;
  - CSC `Tpeak` and RPC `Bx` split by origin. The kept simulated CSC rechits
    must lie inside the -30…40 ns window. The ZeroBias ones show the 25 ns
    bunch structure of out-of-time pileup.

**Result, 2026-11-20 (job 1838686), `qcd_ht400to600`,** made with the first
version of the pairing (each MC file had its own block of whole ZeroBias
files) and with the `all` and `overlay` regions:

- Rerun into the same directory: 973 histograms, 0 differ, cutflow
  identical.
- New directory: seed 1795130693470145817 instead of 1795130558508523195;
  632 histograms differ.
- `check_overlay.py -n 2`: 0 inconsistent merges, 0 repeated ZeroBias
  events, 0 reused.

| file (events, partners' run) | system | MC in → kept | ZeroBias in → kept | merged |
|---|---|---|---|---|
| `_10.root` (13,368, run 382xxx) | CSC | 45.26 → 6.56 | 73.89 → 73.34 | 79.90 |
| | DT | 18.98 → 4.56 | 121.51 → 120.67 | 125.23 |
| | RPC | 4.48 → 0.67 | 22.29 → 22.15 | 22.82 |
| `_100.root` (13,286, run 384xxx) | CSC | 45.24 → 6.73 | 64.84 → 64.38 | 71.11 |
| | DT | 18.84 → 4.14 | 108.29 → 107.56 | 111.71 |
| | RPC | 4.47 → 0.63 | 20.82 → 20.67 | 21.30 |

Means per event. DataClean drops under one rechit per event: ZeroBias events
rarely have a selected jet or muon. Outputs:

- pickles: `/groups/hephy/cms/ang.li/suep_output/overlay_validation_{a,b}`
  (first-version plans: today's code refuses them);
- figures: `suep_plots/overlay_validation_qcd400`.

**Result, 2026-11-24 (job 1920365), `qcd_ht400to600`, event-sized ranges,**
633 histograms (trigger regions only):

- `overlay-plan --file-range 0:2`: the two MC files got the ranges
  [0, 13,368) and [13,368, 26,654) of the sample's stream.
- Rerun into the same directory: 633 histograms, 0 differ, cutflow
  identical. A file outside the plan (`--file-range 2:3`) is refused.
- `check_overlay.py -n 2`: 0 inconsistent merges, 0 repeated ZeroBias
  events, 0 reused. Both files' partners came from one run, 385xxx, with
  ZeroBias rechits per event CSC 70.1, DT 116.6, RPC 29.4.
- Output: `/groups/hephy/cms/ang.li/suep_output/overlay_validation_v2`.

### The full background run (2026-11-24)

`configs_mds_src_bkg_zb`, 21 samples (every background but
`qcd_ht800to1000`, still in production), every file, DataClean on, in
`/groups/hephy/cms/ang.li/suep_output/src_bkg_zb_allfiles`: array job 1920664,
2,918 tasks of 50 files, partition c, 4 workers, 24 GB, 8 h.

The plans (seed 1795520099727694114) drew on 31,280 ZeroBias files with
608,788,820 certified events (1,951 files have none). No sample needs more
than the pool, so no partner is reused:

| samples | MC files | events | largest file |
|---|---|---|---|
| QCD, 8 HT bins | 62,582 | 898.2M | 23,816 |
| W+jets, 1J–4J | 34,939 | 921.9M | 49,452 |
| Z→νν, 6 HT bins | 21,068 | 519.4M | 39,083 |
| tt̄, 3 decays | 26,640 | 1,404.7M | 57,486 |

The largest single sample, tt̄→4q, uses 489.7M of the 608.8M certified events.
`zvv_ht200to400` has 7,820 files: two 0-byte files of its first task are
skipped.

---

## Limits and open points

- **Only the muon rechits are overlaid.** Segments, the HLT MDS clusters and
  the trigger decisions stay simulated, so a trigger efficiency on an
  overlaid sample is the simulation's.
- **Local reconstruction is not additive.** Reconstructing the merged digis
  would give more rechits than merging the rechits, by about 1.7 per event
  (~3%, DY noise study). The merge undercounts by that much.
- **Signal is refused.** The signal samples' rechits carry truth fields
  (`llpIdx`, ...) that ZeroBias rechits lack. The merge needs the same fields
  on both, so a signal sample in an overlay set fails, already at
  `suep-config check`, with an error naming the fields only one side has.
- **ZeroBias occupancy is not yet understood.** The partners above have more
  ZeroBias rechits per event (CSC 65–74, DT 108–122, RPC 21–29) than the DY
  noise study's 2024C ZeroBias events (about CSC 53, DT 95, RPC 20). They
  came from runs 382xxx, 384xxx and 385xxx, and RPC differs between them
  (21–22 vs 29), which points at run dependence; not checked further.
- **No certified fraction in the cutflow.** Only `overlay_zb_reused` is
  recorded. A per-chunk count of certified ZeroBias events would count a
  ZeroBias file once for each chunk that reads it. The pool's Golden fraction,
  measured on 8 files per era task (72 files) on 2026-11-19, is 0.89 overall:
  C 0.80, D 1.00, E 1.00, F 0.99, G 0.82, H 0.76, I-v1 1.00, I-v2 0.53.
