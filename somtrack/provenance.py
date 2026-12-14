"""What was done to the input data before the analysis saw it.

A map, a test or a table is only as honest as the numbers it was given.  When
detections are replaced, steps across gaps are skipped, metrics are log
transformed or batches are centred, the reader has to know -- otherwise a
cleaned data set is read as if it were the raw recording.

Every step that replaces or transforms a value, or removes a detection, a step,
a track, a sample or a metric, is collected here as a :class:`ProcessingStep`
with how much it changed.  The record is written to

*   the report (section "How the input data were processed") and methods.txt,
*   the exported tables (``processing_record``),
*   the results page of the desktop app, above the conclusion, and
*   the command line, at the end of a run.

Steps that are switched off are listed too, marked as not applied, so the
record also says what was *not* done.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .i18n import Joined, Text

STAGE_COORDS = "Coordinates"
STAGE_MATRIX = "Feature matrix"


@dataclass
class ProcessingStep:
    """One thing done (or deliberately not done) to the input data."""

    key: str                 # machine name, e.g. "despike"
    stage: str               # Text: STAGE_COORDS or STAGE_MATRIX
    step: str                # Text: short name of the step
    detail: str              # Text: what it did, with counts
    applied: bool = True     # False: switched off, or nothing to do
    optional: bool = True    # the user can switch it off


@dataclass
class ProcessingRecord:
    steps: list[ProcessingStep] = field(default_factory=list)

    @property
    def applied(self) -> list[ProcessingStep]:
        return [s for s in self.steps if s.applied]

    @property
    def processed(self) -> bool:
        return bool(self.applied)

    def headline(self) -> str:
        if not self.processed:
            return Text("The input data were used as loaded: no step changed a value "
                        "or removed a detection, a sample or a metric.")
        return Text("The input data were processed before the analysis: {n} step(s) "
                    "changed values or removed data. Every step is listed below, so "
                    "the results describe the processed data, not the raw input.",
                    n=len(self.applied))

    def lines(self, applied_only: bool = True) -> list[str]:
        rows = self.applied if applied_only else self.steps
        return [Text("{stage}, {step}: {detail}", stage=Text(s.stage),
                     step=Text(s.step), detail=s.detail) for s in rows]

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "stage": str(Text(s.stage)),
            "step": str(Text(s.step)),
            "applied": "yes" if s.applied else "no",
            "what_was_done": str(s.detail),
            "optional": "yes" if s.optional else "no",
            "key": s.key,
        } for s in self.steps], columns=["stage", "step", "applied", "what_was_done",
                                          "optional", "key"])


# ==========================================================================
# Coordinates -> metrics
# ==========================================================================
def coordinate_steps(settings: dict | None) -> list[ProcessingStep]:
    """The cleaning done by :func:`somtrack.metrics.compute_features`.

    ``settings`` is ``FeatureDataset.track_settings``; it is empty when the
    metrics were read from a table, and the record then says that the program
    cannot know how those numbers were made.
    """
    S = STAGE_COORDS
    if not settings:
        return [ProcessingStep(
            "loaded_table", S, "Metrics read from a table",
            Text("The metrics were read from a table, so any cleaning done when "
                 "that table was made is not known to this program."),
            applied=False, optional=False)]

    out: list[ProcessingStep] = []
    n_det = int(settings.get("n_detections", 0) or 0)
    n_steps = int(settings.get("n_steps", 0) or 0)

    if settings.get("despike", False):
        n = int(settings.get("n_spikes", 0) or 0)
        detail = (Text("{n} single-frame jumps (a detection that leaves and returns "
                       "in the next frame) were replaced by interpolation between the "
                       "neighbouring frames: {pct:.2%} of {total} detections.",
                       n=n, pct=n / max(n_det, 1), total=n_det) if n else
                  Text("Switched on, but no single-frame jump was found in {total} "
                       "detections.", total=n_det))
        out.append(ProcessingStep("despike", S, "Despiking", detail, applied=n > 0))
    else:
        out.append(ProcessingStep(
            "despike", S, "Despiking",
            Text("Switched off: every detection was used as recorded."),
            applied=False))

    if int(settings.get("max_step_frames", 0) or 0) > 0:
        n = int(settings.get("n_gap_steps", 0) or 0)
        detail = (Text("{n} steps that span a detection gap were not used for speeds, "
                       "turns or bouts: {pct:.2%} of {total} steps.",
                       n=n, pct=n / max(n_steps, 1), total=n_steps) if n else
                  Text("Switched on, but no step spanned a detection gap."))
        out.append(ProcessingStep("gaps", S, "Detection gaps", detail, applied=n > 0))
    else:
        out.append(ProcessingStep(
            "gaps", S, "Detection gaps",
            Text("Switched off: a step across a detection gap was measured as if "
                 "the frames were consecutive."),
            applied=False))

    out += _smoothing_steps(settings)

    if settings.get("use_trimmed_stats", False):
        out.append(ProcessingStep(
            "trimming", S, "Trimmed statistics",
            Text("Speed and angle statistics kept only the central {pct:.0%} of "
                 "the values of each track.",
                 pct=float(settings.get("trim_fraction", 0.6)))))

    out += _edge_steps(settings)
    out += _well_centre_steps(settings)
    out += _wall_zone_steps(settings)

    n_in =int(settings.get("tracks_in", 0) or 0)
    n_short = int(settings.get("dropped_short", 0) or 0)
    n_low = int(settings.get("dropped_low_detection", 0) or 0)
    min_spots = int(settings.get("min_spots", 0) or 0)
    if n_short and not n_low:
        out.append(ProcessingStep(
            "track_filter", S, "Tracks dropped",
            Text("{n} of {total} tracks were dropped because they had fewer than "
                 "{min_spots} detections.", n=n_short, total=n_in,
                 min_spots=min_spots)))
    elif n_low:
        out.append(ProcessingStep(
            "track_filter", S, "Tracks dropped",
            Text("{n} of {total} tracks were dropped: {short} with fewer than "
                 "{min_spots} detections, and {low} detected in less than "
                 "{frac:.0%} of the frames of their recording.",
                 n=n_short + n_low, total=n_in, short=n_short,
                 min_spots=min_spots, low=n_low,
                 frac=float(settings.get("min_detected_fraction", 0.0) or 0.0))))
    return out


def _smoothing_steps(settings: dict) -> list[ProcessingStep]:
    """Smoothing as it was applied: a window below 5 frames, or a track no
    longer than the window, is left unsmoothed (see cleaning.smoothing_window)."""
    S = STAGE_COORDS
    w_set = int(settings.get("smoothing_window", 0) or 0)
    if w_set <= 0:
        return []
    w = int(settings.get("smoothing_window_used", 0) or 0)
    if w <= 0:
        return [ProcessingStep(
            "smoothing", S, "Smoothing",
            Text("A smoothing window of {w} frames was set, but smoothing needs at "
                 "least 5 frames, so the coordinates were used as recorded.", w=w_set),
            applied=False)]
    k = int(settings.get("n_smoothed_tracks", 0) or 0)
    total = int(settings.get("tracks_out", 0) or 0)
    if k == 0:
        return [ProcessingStep(
            "smoothing", S, "Smoothing",
            Text("Switched on (a window of {w} frames), but no track was longer than "
                 "the window, so none was smoothed.", w=w),
            applied=False)]
    if k >= total:
        detail = Text("Coordinates were smoothed with a Savitzky-Golay filter over {w} "
                      "frames.", w=w)
    else:
        detail = Text("Coordinates of {k} of {total} tracks were smoothed with a "
                      "Savitzky-Golay filter over {w} frames; the {rest} tracks no "
                      "longer than the window were used as recorded.",
                      k=k, total=total, w=w, rest=total - k)
    return [ProcessingStep("smoothing", S, "Smoothing", detail)]


def _edge_steps(settings: dict) -> list[ProcessingStep]:
    """Edge trimming as it was applied: it needs the image size."""
    S = STAGE_COORDS
    margin = float(settings.get("drop_edge_margin", 0.0) or 0.0)
    if margin <= 0:
        return []
    if not settings.get("edge_margin_active", False):
        return [ProcessingStep(
            "edge", S, "Image edge",
            Text("An edge margin of {m:g} pixels was set, but the image width and "
                 "height were not given, so no detection was removed.", m=margin),
            applied=False)]
    n = int(settings.get("n_edge_removed", 0) or 0)
    if n == 0:
        return [ProcessingStep(
            "edge", S, "Image edge",
            Text("Switched on, but no detection lay within {m:g} pixels of the image "
                 "edge.", m=margin),
            applied=False)]
    return [ProcessingStep(
        "edge", S, "Image edge",
        Text("{n} detections within {m:g} pixels of the image edge were removed.",
             n=n, m=margin))]


def _well_centre_steps(settings: dict) -> list[ProcessingStep]:
    """How the well centres were found (cleaning.well_geometry), when the
    arena is a well plate.  Every position-in-the-well metric is measured from
    this centre, so a centre that had to be taken from the plate layout, or
    guessed from a path that did not cover the well, is recorded with the
    number of animals; the feature table says which ones."""
    S = STAGE_COORDS
    if "well_centres_own_extent" not in settings:
        return []
    own = int(settings.get("well_centres_own_extent", 0) or 0)
    lat = int(settings.get("well_centres_lattice", 0) or 0)
    mid = int(settings.get("well_centres_own_midpoint", 0) or 0)
    total = own + lat + mid
    if mid:
        detail = Text("{n} of {total} animals did not cover their well and lay too far "
                      "from the plate layout, so their well centre is the midpoint of "
                      "their own path, which can lie near the wall. Their "
                      "position-in-the-well metrics may be wrong; they are marked "
                      "'own midpoint' in the column well_centre_source of the feature "
                      "table. Of the remaining centres, {lat} came from the plate layout "
                      "and {own} from the animals' own paths.",
                      n=mid, total=total, lat=lat, own=own)
    elif lat:
        detail = Text("{n} of {total} animals did not cover their well, so their well "
                      "centre was taken from the plate layout of the other wells "
                      "('lattice' in the column well_centre_source of the feature "
                      "table). The remaining centres ({own}) came from the animals' own "
                      "paths.", n=lat, total=total, own=own)
    else:
        return [ProcessingStep(
            "well_centre", S, "Well centres",
            Text("Every one of the {total} animals covered its well, so each well "
                 "centre was the midpoint of the animal's own path.", total=total),
            applied=False, optional=False)]
    return [ProcessingStep("well_centre", S, "Well centres", detail, optional=False)]


def _wall_zone_steps(settings: dict) -> list[ProcessingStep]:
    """Which ring edge_frac counted, and whether its chance level was estimated.

    Neither changes a coordinate, but both change what "time near the wall"
    means, so a run that departs from the equal-area ring of 3.2, or that
    reports the bout-rotation null, says so here."""
    S = STAGE_COORDS
    if "edge_width" not in settings:
        return []
    out: list[ProcessingStep] = []
    w = float(settings.get("edge_width", 0.0) or 0.0)
    lo = float(settings.get("edge_inner_r_min", 0.0))
    hi = float(settings.get("edge_inner_r_max", 0.0))
    if w <= 0:
        out.append(ProcessingStep(
            "wall_zone", S, "Wall zone",
            Text("Time near the wall counted the outer ring that holds half the well "
                 "area (beyond 0.707 of the radius the animals' centres reached)."),
            applied=False))
    else:
        unit = str(settings.get("length_unit", "") or "")
        length = float(settings.get("edge_width_length", w))
        body = settings.get("edge_width_unit") == "body"
        width = Text("{w:g} body lengths", w=w) if body else Text("{w:g} {unit}", w=w, unit=unit)
        parts = [Text("Time near the wall counted an outer ring {width} wide, measured inward "
                      "from the radius the animals' centres reached, instead of the ring "
                      "holding half the well area.", width=width)]
        if body:
            parts.append(Text("A body length was taken as {bl:.3g} {unit}, so the ring was "
                              "{length:.3g} {unit} wide.",
                              bl=float(settings.get("body_length", 0.0)), unit=unit,
                              length=length))
        if hi - lo < 0.005:
            parts.append(Text("Its inner edge lay at {lo:.2f} of that radius, so the inner "
                              "disc held {alo:.0%} of the well area.", lo=lo, alo=lo ** 2))
        else:
            parts.append(Text("Wells differed in size: its inner edge lay at {lo:.2f}-{hi:.2f} "
                              "of the radius, so the inner disc held {alo:.0%}-{ahi:.0%} of "
                              "the well area.", lo=lo, hi=hi, alo=lo ** 2, ahi=hi ** 2))
        if lo <= 0:
            parts.append(Text("In at least one well the ring covered the whole well, so "
                              "edge_frac is 1 there."))
        out.append(ProcessingStep("wall_zone", S, "Wall zone",
                                  Joined(parts, " ", {"zh_TW": ""})))
    n = int(settings.get("edge_null", 0) or 0)
    if n > 0:
        rule = (Text("slid along the wall") if settings.get("edge_null_wall") == "slide"
                else Text("bounced off the wall"))
        out.append(ProcessingStep(
            "wall_null", S, "Wall-zone chance level",
            Text("Each animal was compared with {n} copies of itself that kept its bouts "
                 "but turned each bout by a random angle (seed {seed}); a step that would "
                 "have left the well {rule}. Their mean time in the same ring is "
                 "edge_frac_null, and edge_frac_excess = edge_frac - edge_frac_null.",
                 n=n, seed=int(settings.get("edge_null_seed", 0) or 0), rule=rule)))
    return out


def build_record(features, prep) -> ProcessingRecord:
    """The whole record: coordinate cleaning, then the feature-matrix steps."""
    steps = coordinate_steps(getattr(features, "track_settings", None))
    steps += list(getattr(prep, "record", []) or [])
    return ProcessingRecord(steps)


__all__ = ["ProcessingStep", "ProcessingRecord", "coordinate_steps", "build_record",
           "STAGE_COORDS", "STAGE_MATRIX"]
