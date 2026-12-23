# Design notes

Why the code is the way it is: decisions, the reasons behind them, and the
measurements that settled them. The docstrings say what a function does; the
longer story lives here so the code stays short. For how to *use* the
package, see [configuration.md](configuration.md) and [running.md](running.md).

## Where things are

| Module | Job |
|---|---|
| `config.py` | the one YAML reader and its directives |
| `histdefs.py` | `Axis` / `Histogram` / `Selection`, the variable catalog, regions |
| `fill.py` | expressions, selection columns, filling |
| `inputs.py` | samples, input file lists (xrootd), opening one file |
| `configset.py` | loading a whole set (`ConfigSet`) and its custom columns |
| `checks.py` | static checks and the early expression check |
| `processor.py` | the coffea processor and `run_all` (`suep-run`) |
| `results.py` | finding, reading and merging the pickles; restyle, cutflow, ROOT export |
| `figures.py` | CMS style, figure helpers, 1D and 2D plots |
| `derived.py` | `derived_plots.yaml` and its renderers |
| `gallery.py` | `index.html` |
| `plot.py` | `plot_all` (`suep-plot`) |
| `slurm.py`, `status.py` | submission, completion check, resubmission |
| `corrections.py`, `reweights.py`, `jme.py` | scale factors, reweights, JEC/JER |
| `overlay.py`, `overlay_pool.py`, `propagation.py` | `overlay.yaml`: cleaning the simulated muon rechits and adding ZeroBias ones; which ZeroBias event goes with which simulated one; the helix model behind the cleaning |
| `skim.py` | `suep-skim`: cluster ntuples, and reading them back (`docs/ntuples.md`) |
| `cli.py`, `configtool.py` | the commands |
| `custom/` | the MDS derived columns: `columns.py` (pipeline), `clustering.py`, `llp.py`, `helpers.py`, `params.py` |

Imports run one way: `histdefs` ← `fill` ← `configset` ← `checks` ←
`processor`, and `figures` ← `derived` ← `plot`. `figures.py` and
`configset.py` exist for that reason: the derived plots need the figure
helpers while `plot_all` needs the derived plots, and both the run and the
checks need to load a set.

## Config loading

- **One reader.** Every file of a set goes through `load_config_file`, so a
  directive means the same thing in every file.
- **`_registry` is not `_include`.** Selecting from a pool and merging
  definitions want opposite meanings for an empty value: in a registry a name
  with no value *takes* the pool entry, in a merge `name: null` *deletes* one.
- **`<NAME>` in `_repeat`, not `{NAME}`.** The labels are full of LaTeX
  (`$N_{\mathrm{hits}}$`), so braces were not available as a sigil. A value
  that is exactly one placeholder takes the substitution's type (`hi: <HI>`
  stays an integer, `edges: <EDGES>` a list); embedded in text it is a string.
- **An unknown `_key` is an error.** A misspelled directive (`_extend:`) would
  otherwise be dropped and take everything it should have inherited with it.
- **A `None` is never stored.** In a merge, `name: null` for a key the base
  does not have is dropped: a stored `None` only resurfaces later as an
  unrelated crash.
- **Freshness follows the directives.** `config_sources` lists every file a
  set really reads (`_extends`, `_include`, `_registry` followed). Without it,
  editing a shared fragment left every run that includes it reporting "up to
  date" and plotting stale histograms. `derived_plots.yaml` is deliberately
  not a fill source: it is read at plot time only, so editing an efficiency
  must not force a reprocessing.
- **Regions are the only way to define a histogram** (since 2026-11-10).
  Standalone histograms, the long form and `variants` were removed: three
  ways to write the same thing meant three code paths, and most of the bugs
  found in review sat in the two that the shipped sets did not use.
- **Typed definitions, flat pickles.** The loaders return `Histogram` and
  `Selection` objects; the pickles store `Histogram.to_dict()`, the flat form
  they always stored, so old run directories stay readable.

## Expressions

- Config expressions are evaluated with one namespace passed as `eval`'s
  *globals*. With names split between globals and locals, a lambda or a
  comprehension inside an expression died with `NameError: name 'ak' is not
  defined`: nested scopes resolve names against globals only.
- `custom/` selects objects with the same evaluator (`fill.compile_expr`), so
  a selection means the same thing in a histogram and in the isolation step.

## Selections as columns

Every selection is attached to `events` as a column of its own name.

- **Why.** A histogram can then count what a cut keeps without restating it
  (`ak.sum(events.electron_sel, axis=1)`). The alternative is two copies of
  the same physics, and retuning a working point silently moves only one.
- **Order.** A selection may read another one's column whichever order they
  are written in: what fails is retried until a pass makes no progress, and
  only then is the first remaining failure reported.
- **Missing values** become `False`: `ak.firsts` on an empty event gives
  `None`, which would poison both `ak.sum` and the object filtering.
- **No shadowing.** A selection named after a real branch (`Jet`) is skipped
  with a message; overwriting `events.Jet` would change what every other
  expression means.
- **Fatal when it does not evaluate.** A mask silently missing on one sample
  is a cut silently not applied.
- **Event-level histograms take event-level selections only** (2026-11-10).
  An object mask says which objects pass, not which events; two of them over
  different collections have no event-level reading at all. "Has a passing
  object" is its own selection: `ak.any(events.<sel>, axis=1)`.

## Filling (`fill.py`)

- **Every expression and cut once per chunk** (since 2026-12-22). `_Chunk`
  flattens each expression's result into one array and turns each cut into one
  index into those arrays; a histogram only looks both up. Before, every
  histogram masked the awkward arrays anew. That cost ~8 s per chunk however
  few events it held (2244 histograms, but 75 cuts and 181 expressions), and
  most of the time of a background `_ntuple` run, whose ~149k small files are
  a chunk each. It is now ~0.3 s, with bit-identical pickles.
- **What passes a cut is kept only until the next cut.** Histograms are listed
  cut by cut, and these arrays are large over rechits.
- **An expression must give one value per event or per object.** A per-event
  result longer than the chunk used to be cut off silently; it is now an error.

## Running and outputs

- **Pickles are written atomically** (temporary file, then rename). A task
  killed mid-write leaves only `*.tmp.<pid>`, which no `*.pkl` glob picks up,
  never a truncated pickle under the real name.
- **Which pickles belong to a run.** `suep-plot` on a `suep-submit` directory
  merges exactly the pickles its tasks wrote in *this* submission. Others in
  the directory would be summed in silently, so they are skipped with a
  warning, and a pickle older than the submission counts as stale.
- **`X.pkl` next to `X.part<k>.pkl` is refused**: the whole sample and a
  shard of it would be summed, counting the shard twice.
- **`restyle` replaces, it does not overlay.** The config's definition
  replaces the pickled one (keeping the recorded `per_object`), so a key
  removed from the config stops applying.
- **`max_files`.** A background sample can be far larger than a shape
  comparison needs: DY is 5,575 files against a signal's 25. The cap takes
  the first N of the sorted list, so a capped run is reproducible and can be
  widened later.
- **One table of derived-plot types** (`DERIVED_TYPES`) is read both to decide
  which histograms a plot needs and to pick its renderer. There used to be
  two copies, which is how a type could be added to one and not the other.

## Jets and MET (`jme.py`)

`correct_jets` is wiring around coffea's `CorrectedJetsFactory` (JEC) and the
official `JERSmear` payload (smearing):

1. resolve the payload tags for the era (`jet_jerc.json.gz`), including the
   `*_DATA` tag whose compound is run-dependent;
2. build the per-jet columns the factory reads through its `name_map`:
   `pt_raw` / `mass_raw` (undoing `rawFactor`), `event_rho`, `run`, and the gen
   pT of jets matched within `dR < 0.2` and 3 sigma, which selects the hybrid
   smearing method per jet;
3. pick the requested variation (`JES_Total.up/down`, `JER.up/down`);
4. rebuild the Type-1 MET from the **raw** MET: subtract the vector sum of
   `pT_L2L3Res - pT_L1` over `Jet` and `CorrT1METJet`, muon-subtracted, for
   jets with corrected pT > 15 GeV, `|eta| < 5.2` and EM fraction < 0.9;
5. re-sort the jets by the new pT and drop the helper columns.

**Payloads.** `payload_path` looks in `$CORRECTIONLIB_DATA` first, then the
era's CAT campaign directory, then cvmfs jsonpog-integration. The campaign
directory matters: jsonpog's `2024_Summer24` still carries only
`Summer24Prompt24_V1`, while the 2024 recommendation is `V5` (V3→V4 bumped the
tag without updating the L2L3Residual payloads; V5 is the fixed one). The
`JERSmear` payload is era-independent and shipped next to the module.

**Muon subtraction is asymmetric on purpose.** The jets handed back are the
whole jet, muon content included: that is what the JEC was derived for, and
what jet pT, HT and the jet selections should use. Only the MET sum uses
`1 - muonSubtrFactor`, because MET already counts the muon directly and
correcting its momentum as hadronic energy would double count it.

**Closure of the MET rebuild** (2000 signal events). Feeding the *production*
jet pT through the same machinery reproduces the production Type-1 term to
0.001 GeV (14.165 vs 14.166 GeV mean magnitude), which is what validates the
recipe. Rebuilding with the current calibration lands about 6 GeV from the
stored PuppiMET, because the JEC has moved since the samples were produced:
the stored jets carry a mean correction factor of 1.58 against 1.25 for
`Summer24Prompt24_V5`. That difference is the physics, and the reason to
rebuild rather than keep the stored value. Two fidelity notes: the muon
subtraction is applied here (mean `muonSubtrFactor` about 0.012, a ~1 %
effect) while the production term closes without it; and for PUPPI the L1
factor is exactly 1.0, so `pT_L2L3Res - pT_L1` reduces to the correction
above raw.

## The ZeroBias overlay (`overlay.py`, `overlay_pool.py`, `propagation.py`)

Running it and checking a run: [overlay.md](overlay.md).

- **Before `derive()`, in the processor.** The overlay changes the rechits
  the clusters are built from, so it runs on the chunk as read, right after
  the lumi mask, and `check_expressions` runs it too so expressions on its
  fields validate. It is an input step like the lumi mask, not a derived
  column: `derive()` knows nothing about it.
- **The removed hits stay visible.** `<collection>MC` keeps the input with
  `cleanKeep`, so what the cleaning removed can be plotted against truth
  without a second run (`configs_noise_cleaning`).
- **The propagation is a port, not a rewrite.** `propagation.bend_dphi` keeps
  the DY noise study's arithmetic in its order and dtypes (float32
  kinematics, integer charge), and was checked bit for bit against the
  study's `bend_dphi_z` (`tests_archive/test_propagation.py`, no longer
  run). The cleaning was validated against the study's numbers; a tidier
  expression could move a hit across dR 0.4.
- **One numpy pass per chunk.** The study loops over events with
  (hits x particles) matrices; `_min_over_pairs` builds every pair of the
  chunk with `ak.cartesian` and flattens them, so the per-pair formula runs
  once on plain arrays.
- **No ZeroBias event twice within a sample, decided up front.** A sample is
  thousands of independent array tasks, chunked, run in any order and
  resubmitted. Random draws per task would collide: `wlnu_1j` alone is
  ~430M events against ~610M certified ZeroBias events. So the pairs are
  fixed before any task runs (`overlay_pool`):
  1. per sample, the P pool files are shuffled (seed: the run's seed and the
     sample name); read in that order, each with its certified entries
     shuffled by a splitmix64 hash of (seed, file, entry), they form one
     stream S of every certified event, each once;
  2. the G MC files take consecutive, disjoint ranges of S, each as long as
     the file has entries (start_g = the entries of the files before it);
  3. MC entry j of file g is paired with S[start_g + j]. j is the entry
     number in the MC file, so neither the chunk size nor the task order can
     change a pair.

  Only a sample with more events than the pool certifies runs out: its
  ranges are then shortened in proportion and wrap around, and those events
  are flagged `reused`.
- **Ranges sized by events, which takes a census.** The first version gave
  each MC file a block of k = P // G whole files. That was safe with 1000 MC
  files per sample (k >= 29), but with every file (G up to ~9.4k, k = 3) a
  block of three files often held fewer certified events than a tt̄ or W+1j
  file has entries (~9-14% of their events would have repeated). Sizing by
  events needs two counts that no file records: each pool file's certified
  events and each MC file's entries. `make_plans` opens every file once and
  caches the counts by path, as files never change. Opening a file is mostly
  uproot parsing its header in Python, which holds the GIL: threads alone
  counted the 31k pool files on one core in over an hour, so the counting
  runs in spawned processes (a few threads each, to wait on xrootd), ~25 min
  for the pool and ~145k MC files on 32 cores. That is too heavy for `suep-submit` on the login node,
  so the plans are their own step (`suep-overlay-plan`), and `suep-run` /
  `suep-submit` only read them. A pool file that cannot be opened counts as
  empty, so it is never picked; an unreadable MC file is fatal, since its
  range would be wrong.
- **The picker checks the census.** When a worker first opens a pool file it
  compares the certified events it finds with the plan's count, and stops on
  a difference: a changed file would shift every pair after it.
- **One MC file, one to a few ZeroBias runs.** A ZeroBias file holds ~18.5k
  certified events (~9k-28k by era) and an MC file 3k-57k, so an MC file's
  range covers one to four consecutive files of S. Its partners therefore
  share one to four runs' conditions and pileup, shuffled over the lumi
  sections. This follows from reading the stream file by file; it is not a
  requirement. Interleaving files would mix runs within an MC file, but
  since a touched file is read whole (below), every chunk would then read
  many more files.
- **The plans are frozen files, not a function of the inputs.** The ranges
  depend on the sample's file list, which grows while CRAB delivers.
  `<run>/overlay/` stores the pool list with its counts, and per sample the
  order, entries, starts and lengths explicitly (no numpy stream to
  re-derive, so a numpy upgrade cannot move a pair). Each file is written
  once with an atomic hard link, and an MC file not in it is refused. Plans
  of the first version (no `version: 2`) are refused too.
- **The seed comes from the clock.** Each new run directory pairs
  differently (the user's choice); the seed is in `pool.json`, so a run can
  still be repeated and audited.
- **Shuffled inside a file, at a cost.** Consecutive entries of a ZeroBias
  file share lumi sections. Shuffling them means a chunk needs entries from
  all over the file, so a touched file is read whole (only the rechit,
  Jet, Muon and event-id branches, in steps of 5000 entries), and a file
  shared by two chunks, or by two MC files at the border of their ranges,
  may be read twice.
- **DataClean reuses the set's own definitions.** The ZeroBias prompt objects
  are the cluster isolation's `jet_sel_foriso` / `muon_sel_foriso`, with the
  jet ID from the set's `derive()` run with only the `jet_id` step, so "near
  a jet" means the same for a rechit as for a cluster and nothing is copied.
- **Merged rechits are plain records.** The simulated half carries NanoEvents
  parameters the ZeroBias half lacks; concatenated as they are, awkward would
  make a union type. Both halves are rebuilt from the same field list first.

## Cluster ntuples (`skim.py`)

How to use them: [ntuples.md](ntuples.md).

- **One front half.** `processor.select_and_overlay` (lumi mask, prefilter,
  overlay) is called by both `SuepProcessor.process` and `skim_file`, so an
  ntuple holds exactly the events a direct run derives from. A direct run and
  a skim-then-read run of one file agree bin for bin.
- **NanoAOD-style ROOT, not parquet.** The reading run then goes through the
  coffea Runner and NanoAODSchema unchanged, with every behaviour and
  expression as before. The price is NanoAOD's single level of nesting, so
  the two doubly-jagged cluster fields are stored flat and rebuilt
  (`restore_nested`).
- **Not the coffea Runner for writing.** One ordered output file per input
  file makes resubmission and bookkeeping simple. The Runner hands chunks to
  workers in any order.
- **Counts, not the events, for normalisation.** Only prefiltered events are
  stored (about 8 % of the background). `sumw` and `nevents` must still be
  those of the whole input, so each file carries them.
- **Provenance is checked, not trusted.** The cluster definition is frozen in
  the file. A reading set whose clustering parameters or rechit preselection
  differ would plot clusters it does not describe, so the run stops.
  `cached_clusters` allows only `jet_id` and `cluster_isolation`: `jerc` on
  stored jets would apply the JEC twice.

## Clustering (`custom/clustering.py`)

- **Match RPC, do not merge it** (the default `rpc_mode: match`). RPC rechit
  times are flat in BX in data: only about 19 % of the RPC rechits of a
  ZeroBias event sit at BX 0. Merged into the clustering, RPC noise can push
  a background cluster over `min_samples`; matched afterwards, it can only
  annotate a cluster the CSC or DT rechits already made. The cluster
  variables then keep the values, and the signal region the definition, of
  the standard MDS analysis. Both modes attach the same RPC fields, so one
  config set plots either.
- **Id offsets in a merge.** A DT layer key and an RPC layer key are both
  small integers, and a DT and an RPC chamber code can be identical, so the
  RPC component's ids are offset. The offset is keyed on the system, not on
  the order of the components: RPC is never the primary system, so CSC and DT
  keep the ids they always had and the shift means "RPC" in both merged
  collections.
- **RPC rechit time is not used**, only the BX: see
  [derived-columns.md](derived-columns.md).
- **Memory grows as N² per event**, from the precomputed distance matrix that
  handles the phi wrap-around: see [known-issues.md](known-issues.md).
- **One function per group of fields** (`_position`, `_stations`,
  `_hits_per_unit`, `_first_hit`, `_truth_match`, `_hit_time`,
  `_rpc_content`). The loop that used to compute all of them inline was 170
  lines.

## LLP rechit spread (`custom/llp.py`)

- `_dr_kernel` is compiled with numba because the groups are tiny (about 3
  rechits per LLP): in numpy the loop was about 17 times slower, spending
  almost all of it on per-call dispatch. The results match the numpy version
  to the last ulp (numpy sums pairwise, the kernel in a plain loop).
- `pair_max_hits` is passed to the kernel as an argument: numba would freeze
  a module-level constant into the cached machine code at the first compile.

## Checking a change

A change to the framework must not move a histogram. The recipe used for the
2026-11-10 restructuring: dump the definitions of every set
(`scripts/dump_config.py`), fill one signal and one data file before and
after, and compare bin by bin; for `custom/clustering.py`, compare every
field of every cluster. See also "Checking a change to the framework" in
[running.md](running.md).
