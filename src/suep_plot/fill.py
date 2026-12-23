"""Evaluate config expressions and fill histograms from coffea NanoEvents.

Expressions are written in NanoEvents object syntax and evaluated with these
names in scope:

  * ``events`` — the NanoEvents array (also aliased as ``ev``)
  * ``ak``     — the awkward module
  * ``np``     — numpy
  * a few safe builtins: ``abs``, ``len``, ``min``, ``max``

Examples:  ``events.Jet.pt``,  ``ak.sum(events.Jet.pt, axis=1)``,
``ak.num(events.Muon)``,  ``(events.Jet.pt > 30) & (abs(events.Jet.eta) < 2.4)``.

What is filled is defined in :mod:`suep_plot.histdefs`.
"""

from __future__ import annotations

import functools

import awkward as ak
import hist
import numpy as np

from .histdefs import Histogram, Selection


class FillError(ValueError):
    """An expression that does not evaluate on a sample: fatal, with its context."""


# ── expressions ───────────────────────────────────────────────────


_SAFE_BUILTINS = {"abs": abs, "len": len, "min": min, "max": max}


@functools.lru_cache(maxsize=None)
def compile_expr(expr: str):
    """Compile an expression string into a callable(events) -> array."""
    code = compile(expr, "<config expression>", "eval")

    def _eval(events):
        # One namespace, as eval's *globals*: nested scopes (a lambda, a
        # comprehension) resolve names there, not in eval's locals.
        return eval(  # noqa: S307 - trusted config expressions
            code,
            {"__builtins__": _SAFE_BUILTINS,
             "events": events, "ev": events, "ak": ak, "np": np},
        )

    return _eval


def is_missing_branch(exc: BaseException) -> bool:
    """Whether *exc* is an expression reading a field the events do not have."""
    return isinstance(exc, AttributeError) and "no field named" in str(exc)


def selection_mask(selection, events):
    """A selection's mask; ``missing: false`` turns an absent branch into False.

    Only an absent field is forgiven -- any other error, or an absent field in
    a selection without ``missing: false``, still raises.
    """
    try:
        return compile_expr(selection.expression)(events)
    except AttributeError as e:
        if selection.missing is False and is_missing_branch(e):
            return np.zeros(len(events), dtype=bool)
        raise


def prefilter_mask(expression: str, sel_defs: dict, events) -> np.ndarray:
    """The mask of histograms.yaml's ``prefilter``, on events as read.

    *expression* combines selection names with & | ~ and parentheses.  It
    runs before the overlay and the derived columns, so its selections can
    read stored branches only (trigger bits, flags).  An object-level mask or
    a failing expression is fatal.
    """
    from .histdefs import prefilter_names

    masks = {}
    for name in prefilter_names(expression):
        try:
            mask = selection_mask(sel_defs[name], events)
        except Exception as e:  # noqa: BLE001 - re-raised, explained
            raise FillError(f"prefilter selection '{name}' "
                            f"({sel_defs[name].expression!r}) does not evaluate on "
                            "the events as read (before the overlay and the derived "
                            f"columns): {type(e).__name__}: {e}") from e
        if is_jagged(mask):
            raise FillError(f"prefilter selection '{name}' is per object; "
                            "a prefilter keeps or drops whole events")
        if isinstance(mask, ak.Array):
            mask = ak.fill_none(mask, False)
        masks[name] = np.asarray(mask, dtype=bool)
    keep = eval(expression, {"__builtins__": {}}, masks)  # names and & | ~ only
    return np.broadcast_to(np.asarray(keep, dtype=bool), (len(events),)).copy()


def is_jagged(arr) -> bool:
    """One entry per object (a jagged array) rather than one per event."""
    return isinstance(arr, ak.Array) and arr.ndim > 1


# ── selection columns ─────────────────────────────────────────────


def attach_selection_columns(events, sel_defs: dict, sample: str = "?"):
    """Attach every ``selections.yaml`` mask to *events* as a column of its name.

    After this ``events.<selection>`` is the mask, so an expression can use a
    cut without restating it (``ak.sum(events.electron_sel, axis=1)``).
    Object-level masks stay jagged; missing values become False.

    Called once per chunk, after the derived columns are attached.  A
    selection may read another one's column, in either order.  One that does
    not evaluate is fatal (:class:`FillError`); one named after an existing
    field of ``events`` is skipped, with a message, so it cannot shadow a
    real branch.  Returns *events* with the columns added.
    """
    pending = []
    for name, sel in sel_defs.items():
        if name in events.fields:
            print(f"  (selection '{name}' is already a field of events; "
                  "not attaching it as a column)")
            continue
        pending.append((name, sel.expression))
    # Selections may read each other's columns: retry what failed until a
    # pass makes no progress, then the first remaining failure is real.
    # 'missing: false' is honoured only then: before, an absent field may be
    # a selection column not attached yet.
    while pending:
        failed = []
        for name, expr in pending:
            try:
                mask = compile_expr(expr)(events)
            except Exception as e:  # noqa: BLE001 - re-raised below if it persists
                failed.append((name, expr, e))
                continue
            if isinstance(mask, ak.Array):
                mask = ak.fill_none(mask, False)
            events = ak.with_field(events, mask, name)
        if len(failed) == len(pending):
            forgiven = [(n, x, e) for n, x, e in failed
                        if sel_defs[n].missing is False and is_missing_branch(e)]
            if not forgiven:
                name, expr, e = failed[0]
                raise FillError(f"selection '{name}' ({expr!r}) failed on sample "
                                f"'{sample}': {type(e).__name__}: {e}") from e
            for name, _, _ in forgiven:
                events = ak.with_field(events, np.zeros(len(events), dtype=bool), name)
            failed = [f for f in failed if f not in forgiven]
        pending = [(n, x) for n, x, _ in failed]
    return events


def prepare_events(events, derive_fn, settings, sel_defs, sample: str = "?"):
    """What every expression sees: derived columns, then selection columns."""
    if derive_fn is not None:
        events = derive_fn(events, settings, sel_defs)
    return attach_selection_columns(events, sel_defs, sample)


# ── filling ───────────────────────────────────────────────────────


def build_histograms(hist_defs: dict, sample_names: list[str]) -> dict[str, hist.Hist]:
    """Create an empty hist.Hist for every histogram, with a dataset axis."""
    histograms = {}
    for name, h in hist_defs.items():
        # The default x title is the histogram's name; a y axis has none.
        axes = [axis.hist_axis(axis_name, default)
                for axis, axis_name, default in zip(h.axes, "xy", (name, ""))]
        histograms[name] = hist.Hist(
            hist.axis.StrCategory(sample_names, name="dataset", growth=True),
            *axes, storage=hist.storage.Weight())
    return histograms


def _flatten(arr, missing) -> tuple[np.ndarray, np.ndarray | None]:
    """An expression's result as one flat array in event order, and its layout.

    The layout is the number of objects in each event, or None for a result
    with one value per event.  Expressions like ``ak.firsts(...)`` or
    ``.nearest(...)`` yield ``None`` entries: a ``None`` event has no objects,
    and a ``None`` value becomes *missing*.
    """
    if not is_jagged(arr):
        if isinstance(arr, ak.Array):
            arr = ak.fill_none(arr, missing)
        return np.asarray(arr), None
    arr = ak.fill_none(ak.fill_none(arr, [], axis=0), missing)
    counts = np.asarray(ak.num(arr), dtype=np.int64)
    flat = np.asarray(ak.flatten(arr, axis=None))
    if len(flat) != counts.sum():
        raise ValueError("the expression gives a list per object, not one value")
    return flat, counts


def object_selection_on_event_histogram(name: str, selections: list, sample: str) -> str:
    """The error for a per-event histogram that lists a per-object selection.

    An object-level mask says which objects pass, not which events: there is
    no single event-level reading of it (and of two of them over different
    collections, none at all).  The event-level cut is its own selection.
    """
    example = selections[0]
    return (f"histogram '{name}' fills once per event, but selection(s) "
            f"{selections} have one entry per object (sample '{sample}'). "
            "Write the event-level cut as a selection of its own, e.g. "
            f"\"ak.any(events.{example}, axis=1)\", and list that instead")


def same_object_counts(mask, values) -> bool:
    """Whether a per-object *mask* has one entry per object of *values*."""
    n_mask = ak.fill_none(ak.num(mask, axis=1), -1)
    n_values = ak.fill_none(ak.num(values, axis=1), -1)
    return bool(ak.all(n_mask == n_values))


def object_selection_over_other_collection(name: str, selections: list,
                                           sample: str) -> str:
    """The error for an object mask that does not match the histogram's objects."""
    return (f"histogram '{name}': selection(s) {selections} do not have one "
            f"entry per object of the histogram's expression (sample "
            f"'{sample}') -- they select objects of another collection. An "
            "object-level selection can only filter the collection it is "
            "written over")


def _weight_or_one(extra) -> np.ndarray:
    """A histogram's extra weights; a missing or non-finite one counts as 1.

    The same convention as a reweight applied globally
    (:meth:`reweights.Reweighter.event_weight`), so ``weight: "@map"`` on one
    histogram and the map registered for the whole sample agree.
    """
    if isinstance(extra, ak.Array):
        extra = ak.fill_none(extra, 1.0)
    w = np.asarray(extra, dtype=np.float64)
    return np.where(np.isfinite(w), w, 1.0)


def _per_object(h: Histogram, evaluate, sample: str) -> bool:
    """Whether a histogram fills one entry per object, read off its expression."""
    jagged = {is_jagged(evaluate("histogram", h.name, "expression", axis.expression))
              for axis in h.axes}
    if len(jagged) > 1:
        raise FillError(f"histogram '{h.name}': its x and y expressions must "
                        "both give one entry per object, or both one per event "
                        f"(sample '{sample}')")
    return jagged.pop()


class _Chunk:
    """A chunk during the fill: every expression and cut worked out only once.

    A set has thousands of histograms, but a few hundred expressions and
    fewer than a hundred cuts.  Masking the awkward arrays anew for every
    histogram cost ~8 s per chunk, however few events it held; instead, each
    expression is flattened once and a cut is one index into the flat arrays.

    Expression results are kept for the lifetime of the chunk.  What passes a
    cut is kept until the next cut only: histograms are listed cut by cut, and
    over rechits these arrays are large.
    """

    def __init__(self, events, sel_defs: dict[str, Selection], sample: str,
                 weight: np.ndarray, named_weights: dict):
        self.events = events
        self.n_events = len(events)
        self.sel_defs = sel_defs
        self.sample = sample
        self.weight = weight
        self.named_weights = named_weights
        self.selections: dict = {}    # name -> mask, as evaluated
        self._results: dict = {}      # expression -> result, as evaluated
        self._flat_values: dict = {}  # expression -> (values, layout)
        self._flat_masks: dict = {}   # selection -> (mask, layout)
        self._layouts: dict = {}      # bytes of a layout -> the one array kept of it
        self._cut: tuple | None = None
        self._passing: dict = {}      # layout -> what passes the current cut

    def _eval_expr(self, expr: str):
        if expr not in self._results:
            if expr.startswith("@"):
                if expr[1:] not in self.named_weights:
                    raise KeyError(f"unknown reweight map or correction '{expr}'")
                self._results[expr] = self.named_weights[expr[1:]](self.events)
            else:
                self._results[expr] = compile_expr(expr)(self.events)
        return self._results[expr]

    def evaluate(self, kind: str, name: str, key: str, expr: str):
        """*expr* on the events; a failure names the *kind* and *name* using it."""
        try:
            return self._eval_expr(expr)
        except Exception as e:  # noqa: BLE001 - re-raised with its context
            raise FillError(f"{kind} '{name}' ({key}: {expr!r}) failed on sample "
                            f"'{self.sample}': {type(e).__name__}: {e}") from e

    def selection(self, sel_name: str):
        """A selection's mask over the events or objects, missing values False."""
        if sel_name not in self.selections:
            selection = self.sel_defs[sel_name]
            try:
                sel = self.evaluate("selection", sel_name, "expression",
                                    selection.expression)
            except FillError as e:
                if not (selection.missing is False
                        and is_missing_branch(e.__cause__)):
                    raise
                sel = np.zeros(self.n_events, dtype=bool)
            if isinstance(sel, ak.Array):
                sel = ak.fill_none(sel, False)
            level = selection.level
            if level is not None and (level == "object") != is_jagged(sel):
                kind = "object" if is_jagged(sel) else "event"
                raise FillError(f"selection '{sel_name}' is declared 'level: {level}' "
                                f"but its mask has one entry per {kind} (sample "
                                f"'{self.sample}'); drop the key, it is inferred")
            self.selections[sel_name] = sel
        return self.selections[sel_name]

    def _flatten(self, arr, missing):
        """:func:`_flatten`, checked, with equal layouts being one array."""
        flat, layout = _flatten(arr, missing)
        if layout is not None:
            layout = self._layouts.setdefault(layout.tobytes(), layout)
        n_lists = flat.shape if layout is None else layout.shape
        if n_lists != (self.n_events,):
            raise ValueError(f"the expression gives an array of shape {n_lists} "
                             f"for {self.n_events} events")
        return flat, layout

    def values(self, expr: str):
        """An axis expression's ``(values, layout)``; a missing value is NaN."""
        if expr not in self._flat_values:
            self._flat_values[expr] = self._flatten(self._eval_expr(expr), np.nan)
        return self._flat_values[expr]

    def mask(self, sel_name: str):
        """A selection's ``(mask, layout)``."""
        if sel_name not in self._flat_masks:
            self._flat_masks[sel_name] = self._flatten(self.selection(sel_name), False)
        return self._flat_masks[sel_name]

    def passing(self, selections: tuple, layout):
        """The entries passing all *selections*, and the event of each.

        An entry is an object of *layout*, or an event if that is None.
        """
        if selections != self._cut:
            self._cut, self._passing = selections, {}
        if id(layout) not in self._passing:
            masks = [self.mask(s) for s in selections]
            keep = np.ones(self.n_events, dtype=bool)
            for mask, mask_layout in masks:
                if mask_layout is None:
                    keep = keep & mask
            if layout is None:
                entries = events = np.flatnonzero(keep)
            else:
                event_of = np.repeat(np.arange(self.n_events), layout)
                keep = keep[event_of]
                for mask, mask_layout in masks:
                    if mask_layout is not None:
                        keep = keep & mask
                entries = np.flatnonzero(keep)
                events = event_of[entries]
            self._passing[id(layout)] = entries, events
        return self._passing[id(layout)]

    def entry_weights(self, h: Histogram, layout, entries, events) -> np.ndarray:
        """The weight of each of the *entries*: its event's, times ``h.weight``."""
        if not h.weight:
            return self.weight[events]
        extra = self.evaluate("histogram", h.name, "weight", h.weight)
        if not is_jagged(extra):
            return (self.weight * _weight_or_one(extra))[events]
        if layout is None:      # per-object weights multiply into one per event
            per_event = ak.prod(ak.fill_none(extra, 1.0), axis=1)
            return (self.weight * _weight_or_one(per_event))[events]
        flat, weight_layout = self._flatten(extra, 1.0)
        if weight_layout is not layout:
            raise ValueError(
                f"object-level weight '{h.weight}' does not match the object "
                "structure of this histogram's expression (both must use the "
                "same collection)")
        return self.weight[events] * _weight_or_one(flat)[entries]


def fill_histograms(
    histograms: dict[str, hist.Hist],
    hist_defs: dict[str, Histogram],
    sel_defs: dict[str, Selection],
    events,
    sample: str,
    weight: np.ndarray | None = None,
    named_weights: dict | None = None,
    layout: dict | None = None,
) -> dict:
    """Fill all histograms from a chunk of NanoEvents.

    Whether a histogram (or a selection) works per object or per event is read
    off its expression: a jagged result is one entry per object.  An
    expression that does not evaluate is fatal (:class:`FillError`), naming
    the histogram, the sample and the expression.

    An object-level selection filters the objects a per-object histogram
    fills.  On a per-event histogram it is an error: the event-level cut
    ("has a passing object") is written as a selection of its own.

    Histogram ``weight`` entries may be NanoEvents expressions or ``"@name"``
    references to a reweight map or a correction (*named_weights*: ``{name:
    events -> weights}``, already resolved for this sample -- see
    :func:`reweights.reweight_weights` and
    :func:`corrections.correction_weights`).  Either may evaluate to a
    jagged (per-object) array: for per-object histograms each object is then
    weighted individually; for event-level histograms the per-object weights
    are multiplied into one weight per event.  A missing or non-finite weight
    counts as 1, as it does for a reweight applied globally.

    *layout*, if given, receives ``{histogram: per_object}`` for every
    histogram filled.  Returns the selection cache (name -> evaluated mask) so
    callers (e.g. the cutflow) can reuse the results without re-evaluating.
    """
    if weight is None:
        weight = np.ones(len(events), dtype=np.float64)
    chunk = _Chunk(events, sel_defs, sample, weight, named_weights or {})

    for name, h in hist_defs.items():
        if name not in histograms:
            continue
        object_sels = [s for s in h.selections if is_jagged(chunk.selection(s))]
        per_object = _per_object(h, chunk.evaluate, sample)
        if layout is not None:
            layout[name] = per_object
        if object_sels and not per_object:
            raise FillError(object_selection_on_event_histogram(
                name, object_sels, sample))
        try:
            _fill(histograms[name], h, chunk, object_sels)
        except FillError:
            raise
        except Exception as e:  # noqa: BLE001 - re-raised with its context
            raise FillError(f"histogram '{name}' could not be filled on sample "
                            f"'{sample}': {type(e).__name__}: {e}") from e

    return chunk.selections


def _fill(target: hist.Hist, h: Histogram, chunk: _Chunk, object_sels: list) -> None:
    """Fill one histogram (1D or 2D) from the entries passing its selections.

    Non-finite values are dropped, and with them their weights.
    """
    flat, layouts = zip(*[chunk.values(axis.expression) for axis in h.axes])
    layout = layouts[0]
    # A mask filters the objects of the collection it was made over; over
    # another collection it would pair objects by position.
    other = [s for s in object_sels if chunk.mask(s)[1] is not layout]
    if other:
        raise FillError(object_selection_over_other_collection(
            h.name, other, chunk.sample))
    if any(axis_layout is not layout for axis_layout in layouts):
        raise ValueError("its x and y expressions do not have the same objects")

    entries, events = chunk.passing(h.selections, layout)
    values = [np.asarray(v[entries], dtype=np.float64) for v in flat]
    weights = chunk.entry_weights(h, layout, entries, events)

    valid = np.isfinite(weights)
    for v in values:
        valid = valid & np.isfinite(v)
    target.fill(dataset=chunk.sample, weight=weights[valid],
                **{axis_name: v[valid] for axis_name, v in zip("xy", values)})
