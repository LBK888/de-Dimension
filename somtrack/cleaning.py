"""Coordinate cleaning and recording-level settings, worked out before any metric.

Three things happen to the coordinates before they become metrics (3.2):

1. **Despiking.**  A frame where the detection jumps away and comes straight
   back (A -> B -> A, within one frame) is a detection error, not a movement,
   and is replaced by linear interpolation.
2. **No step across a detection gap.**  A step is taken only between two
   consecutive frames.  The positions on either side of a gap are kept, the
   track stays one track, but the displacement across the gap is not a step:
   it is neither a speed, nor a turn, nor part of a bout or a rest.
3. **Recording-level settings.**  The movement threshold, the convention of
   the body-angle column and, for well plates, the centre of every well are
   worked out from all tracks of a recording together.

Everything here is described with its formula in ``docs/METRICS.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import TrackConfig

# step-size bins (pixels) for the turn-coherence threshold
TURN_EDGES_PX = (0.3, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, math.inf)
MAX_MEDIAN_TURN = 45.0      # deg: halfway between coherent travel (~20) and random (90)
MIN_BIN_STEPS = 50          # bins with fewer steps do not vote
MAX_THRESHOLD_TRACKS = 400  # tracks sampled for the recording-level estimates

# well geometry, as fractions of the well radius
EDGE_R = 1 / math.sqrt(2)   # outer ring holding half the well area
CENTRE_R = 0.5              # inner disc holding a quarter of the well area
OFFWELL_R = 1.3             # beyond this the detection is not the animal in this well
NEAR = 0.6                  # x diameter: a position this close to a lattice centre is in that well


# ==========================================================================
# Per track
# ==========================================================================
@dataclass
class CleanTrack:
    """One track after despiking, with the gap structure of its steps."""

    uid: object
    source: str
    group: object
    replicate: object
    t: np.ndarray            # calibrated time, n
    frames: np.ndarray       # integer frame index, n
    x: np.ndarray            # calibrated, despiked, n
    y: np.ndarray
    spike: np.ndarray        # n, True where a detection was replaced
    jump: np.ndarray         # n, excursion of a replaced detection (length unit)
    valid: np.ndarray        # n-1, True where the step joins consecutive frames
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    smoothed: bool = False   # the Savitzky-Golay filter was applied to x and y

    @property
    def n(self) -> int:
        return self.t.size


def despike(frames, x, y, min_dist: float, return_ratio: float = 0.25):
    """Replace single-frame jump-and-return detections by interpolation.

    Frame *i* is a spike when, with *k* the last kept frame before it,

        min(|p_i - p_k|, |p_{i+1} - p_i|) > min_dist   and
        |p_{i+1} - p_k| < return_ratio * min(|p_i - p_k|, |p_{i+1} - p_i|)

    and frames k..i+1 are consecutive.  Comparing with the last *kept* frame
    handles alternations (A B A B A): every B is removed and every A kept.
    Returns (x, y, spike mask, excursion).
    """
    f = np.asarray(frames, np.int64)
    x = np.asarray(x, float).copy()
    y = np.asarray(y, float).copy()
    n = f.size
    spike = np.zeros(n, bool)
    jump = np.zeros(n)
    if n < 3:
        return x, y, spike, jump
    fl, xl, yl = f.tolist(), x.tolist(), y.tolist()
    hyp = math.hypot
    last = 0
    for i in range(1, n - 1):
        if fl[i + 1] - fl[i] != 1 or fl[i] - fl[i - 1] != 1 or fl[i] - fl[last] != i - last:
            last = i
            continue
        xi, yi = xl[i], yl[i]
        dp = hyp(xi - xl[last], yi - yl[last])
        dn = hyp(xl[i + 1] - xi, yl[i + 1] - yi)
        m = dp if dp < dn else dn
        if m > min_dist and hyp(xl[i + 1] - xl[last], yl[i + 1] - yl[last]) < return_ratio * m:
            spike[i] = True
            jump[i] = m
        else:
            last = i
    if spike.any():
        kept = ~spike
        x[spike] = np.interp(f[spike], f[kept], x[kept])
        y[spike] = np.interp(f[spike], f[kept], y[kept])
    return x, y, spike, jump


def clean_track(sub: pd.DataFrame, cfg: TrackConfig, uid=None) -> CleanTrack:
    """Calibrate, despike and mark the gaps of one track (rows sorted by time)."""
    if not sub["t"].is_monotonic_increasing:
        sub = sub.sort_values("t", kind="stable")
    scale = 1.0 if cfg.coords_are_calibrated else cfg.pixel_size
    tscale = 1.0 if cfg.times_are_calibrated else cfg.frame_interval
    t_raw = sub["t"].to_numpy(float)
    per_frame = cfg.frame_interval if cfg.times_are_calibrated else 1.0
    frames = np.rint(t_raw / max(per_frame, 1e-12)).astype(np.int64)

    x = sub["x"].to_numpy(float) * scale
    y = sub["y"].to_numpy(float) * scale
    t = t_raw * tscale
    if cfg.despike and x.size >= 3:
        # pixel thresholds are converted with pixel_size even for calibrated input
        x, y, spike, jump = despike(frames, x, y, cfg.spike_min_px * cfg.pixel_size,
                                    cfg.spike_return_ratio)
    else:
        spike, jump = np.zeros(x.size, bool), np.zeros(x.size)

    w = smoothing_window(cfg)
    smoothed = bool(w and x.size > cfg.smoothing_window)
    if smoothed:
        from scipy.signal import savgol_filter

        x = savgol_filter(x, w, 2)
        y = savgol_filter(y, w, 2)

    df_ = np.diff(frames)
    dt = np.diff(t)
    valid = np.isfinite(dt) & (dt > 0)
    if cfg.max_step_frames and cfg.max_step_frames > 0:
        valid &= (df_ >= 1) & (df_ <= cfg.max_step_frames)

    extras: dict[str, np.ndarray] = {}
    for col in ("area", "major", "minor", "angle", "intensity_mean", "intensity_std",
                "diameter", "z"):
        if col in sub.columns:
            v = sub[col].to_numpy(float)
            if col == "area" and not cfg.coords_are_calibrated:
                v = v * scale ** 2
            elif col in ("major", "minor", "diameter") and not cfg.coords_are_calibrated:
                v = v * scale
            extras[col] = v

    first = sub.iloc[0]
    group = first["group"] if "group" in sub else ""
    rep = first["replicate"] if "replicate" in sub else ""
    source = str(first["source"]) if "source" in sub else f"{group}|{rep}"
    return CleanTrack(uid=uid, source=source, group=group, replicate=rep, t=t,
                      frames=frames, x=x, y=y, spike=spike, jump=jump, valid=valid,
                      extras=extras, smoothed=smoothed)


def smoothing_window(cfg: TrackConfig) -> int:
    """The Savitzky-Golay window actually used, in frames; 0 when there is none.

    A window below 5 frames is not applied, and an even one is made odd.
    """
    w = int(cfg.smoothing_window or 0)
    return (w | 1) if w >= 5 else 0


# ==========================================================================
# Recording-level settings
# ==========================================================================
def _sample(tracks: list[CleanTrack]) -> list[CleanTrack]:
    if len(tracks) <= MAX_THRESHOLD_TRACKS:
        return tracks
    step = int(math.ceil(len(tracks) / MAX_THRESHOLD_TRACKS))
    return tracks[::step]


def turn_coherence_table(tracks: list[CleanTrack], px_len: float,
                         edges=TURN_EDGES_PX) -> tuple[pd.DataFrame, float]:
    """Where real displacement starts, judged by whether consecutive steps agree.

    When the detected centre only flickers between neighbouring positions,
    consecutive steps reverse, so the turn between them is near 180 deg; real
    travel keeps its direction.  For each step-size bin (pixels) the table gives
    the median |turn| to the next step, counted when that next step is at least
    as large as the bin's lower edge.  The threshold is the lower edge of the
    first bin from which every larger bin with at least ``MIN_BIN_STEPS``
    steps has a median turn below ``MAX_MEDIAN_TURN``.  NaN when none qualifies.
    """
    S, NX, T = [], [], []
    for c in _sample(tracks):
        if c.n < 3:
            continue
        dx, dy = np.diff(c.x), np.diff(c.y)
        s = (np.hypot(dx, dy) / px_len).astype(np.float32)
        ok = c.valid[:-1] & c.valid[1:]
        turn = np.abs(np.degrees(_wrap_pi(np.diff(np.arctan2(dy, dx))))).astype(np.float32)
        S.append(s[:-1][ok]); NX.append(s[1:][ok]); T.append(turn[ok])
    if not S:
        return pd.DataFrame(), np.nan
    S, NX, T = map(np.concatenate, (S, NX, T))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (S > a) & (S <= b)
        mm = m & (NX > a)
        rows.append({"step_px_from": a, "step_px_to": b, "n_steps": int(m.sum()),
                     "median_turn_to_next_deg": float(np.median(T[mm])) if mm.any() else np.nan})
    tab = pd.DataFrame(rows)
    ok = (tab["median_turn_to_next_deg"] < MAX_MEDIAN_TURN) | (tab["n_steps"] < MIN_BIN_STEPS)
    thr = np.nan
    for i in range(len(tab)):
        if ok.iloc[i:].all() and tab["n_steps"].iloc[i:].max() >= MIN_BIN_STEPS:
            thr = float(tab["step_px_from"].iloc[i])
            break
    return tab, thr


def otsu_speed_threshold(tracks: list[CleanTrack]) -> float:
    """Otsu split of the pooled log-speed histogram (valid steps only)."""
    speeds = []
    for c in _sample(tracks):
        dt = np.diff(c.t)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.hypot(np.diff(c.x), np.diff(c.y)) / dt
        s = s[c.valid & np.isfinite(s) & (s > 0)]
        speeds.append(s)
    if not speeds:
        return np.nan
    allsp = np.concatenate(speeds)
    if allsp.size < 50:
        return float(np.percentile(allsp, 10)) if allsp.size else np.nan
    logs = np.log10(allsp)
    hist, e = np.histogram(logs, bins=128)
    p = hist / hist.sum()
    centres = 0.5 * (e[:-1] + e[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    k = int(np.nanargmax(sigma_b))
    return float(min(10 ** centres[k], np.median(allsp)))


def frame_duration(tracks: list[CleanTrack], cfg: TrackConfig) -> float:
    """Time per frame: ``frame_interval``, or the median step time for calibrated T."""
    if not cfg.times_are_calibrated:
        return float(cfg.frame_interval)
    dts = [np.diff(c.t)[c.valid] for c in _sample(tracks) if c.n > 1]
    dts = np.concatenate(dts) if dts else np.array([])
    return float(np.median(dts)) if dts.size else float(cfg.frame_interval)


def movement_threshold(tracks: list[CleanTrack], cfg: TrackConfig) -> tuple[float, dict]:
    """Speed above which a step counts as movement, and how it was chosen.

    Order of precedence: an explicit ``halt_speed_threshold``; the fixed
    ``halt_threshold_px`` when ``auto_halt_threshold`` is off; otherwise the
    ``auto_halt_method`` ("turn": turn coherence, "otsu": Otsu on log speed),
    falling back to Otsu and then to the fixed step when a method finds none.
    """
    frame_dt = frame_duration(tracks, cfg)
    px_len = cfg.pixel_size
    fixed = cfg.halt_threshold_px * px_len / max(frame_dt, 1e-12)
    info: dict = {"frame_interval": frame_dt}
    if cfg.halt_speed_threshold and cfg.halt_speed_threshold > 0:
        info["method"] = "explicit speed"
        thr = float(cfg.halt_speed_threshold)
    elif not cfg.auto_halt_threshold:
        info["method"] = "fixed step"
        thr = fixed
    else:
        thr = np.nan
        if cfg.auto_halt_method == "turn":
            tab, thr_px = turn_coherence_table(tracks, px_len)
            info["turn_table"] = tab
            if np.isfinite(thr_px):
                info["method"] = "turn coherence"
                thr = thr_px * px_len / max(frame_dt, 1e-12)
        if not np.isfinite(thr):
            o = otsu_speed_threshold(tracks)
            if np.isfinite(o):
                info["method"] = "otsu" + (" (turn coherence found none)"
                                           if cfg.auto_halt_method == "turn" else "")
                thr = o
        if not np.isfinite(thr):
            info["method"] = "fixed step (automatic methods found none)"
            thr = fixed
    info["speed"] = float(thr)
    info["step_length"] = float(thr * frame_dt)
    info["step_px"] = float(thr * frame_dt / px_len) if px_len > 0 else np.nan
    return float(thr), info


def axial_diff_deg(a, b) -> np.ndarray:
    """Smallest angle between two undirected axes, in [0, 90] degrees."""
    d = (np.asarray(a, float) - np.asarray(b, float)) % 180.0
    return np.minimum(d, 180.0 - d)


def axial_mean2_deg(a, b) -> np.ndarray:
    """Axial mean of two undirected angles (doubling-angle method), degrees."""
    a2, b2 = np.radians(2 * np.asarray(a, float)), np.radians(2 * np.asarray(b, float))
    return np.degrees(np.arctan2(np.sin(a2) + np.sin(b2), np.cos(a2) + np.cos(b2))) / 2.0


def body_angle_convention(tracks: list[CleanTrack], step_threshold: float) -> tuple[bool, dict]:
    """Whether the body-angle column counts y upwards while the coordinates count it down.

    Animals swim along their body axis, so during clearly fast steps (more than
    twice the movement threshold) the axial angle between travel and body should
    be small.  Both conventions are tried; the one with the smaller median wins.
    Returns (flip_y, {"same": median, "flip_y": median}).
    """
    med = {}
    for conv in ("same", "flip_y"):
        vals = []
        for c in _sample(tracks):
            if "angle" not in c.extras or c.n < 3:
                continue
            dx, dy = np.diff(c.x), np.diff(c.y)
            ok = c.valid & (np.hypot(dx, dy) > 2 * step_threshold)
            if not ok.any():
                continue
            h = np.degrees(np.arctan2(-dy if conv == "flip_y" else dy, dx))
            ap = c.extras["angle"]
            vals.append(axial_diff_deg(h[ok], axial_mean2_deg(ap[:-1], ap[1:])[ok]))
        v = np.concatenate(vals) if vals else np.array([])
        v = v[np.isfinite(v)]
        med[conv] = float(np.median(v)) if v.size else np.nan
    flip = bool(np.isfinite(med["flip_y"]) and
                (not np.isfinite(med["same"]) or med["flip_y"] < med["same"]))
    return flip, med


# ==========================================================================
# Well plates
# ==========================================================================
def _lattice_axis(reliable: np.ndarray, med: np.ndarray, D: float) -> np.ndarray:
    """Assign each animal the well line (column or row) nearest its median position."""
    out = np.full(len(med), np.nan)
    ref = np.sort(np.asarray(reliable, float))
    if ref.size == 0:
        return out
    lines = np.array([c.mean() for c in np.split(ref, np.flatnonzero(np.diff(ref) > D / 2) + 1)])
    pitch = np.nan
    if len(lines) >= 2:
        d = np.diff(lines)
        pitch = float(np.median(d / np.maximum(1, np.round(d / d.min()))))
    for i, m in enumerate(med):
        j = int(np.argmin(np.abs(lines - m)))
        if abs(lines[j] - m) <= NEAR * D:
            out[i] = lines[j]
        elif np.isfinite(pitch):
            out[i] = lines[j] + np.round((m - lines[j]) / pitch) * pitch
    return out


def well_geometry(tracks: list[CleanTrack], diameter: float = 0.0,
                  reliable_frac: float = 0.8) -> pd.DataFrame:
    """Centre and radius of each animal's well, for the tracks of one recording.

    The diameter the centroid can reach is the 95th percentile of the animals'
    extents (0.5th-99.5th percentile range of x and y) unless given.  Animals
    whose extent covers at least ``reliable_frac`` of it in both axes are
    centred on the midpoint of their own extent; the others are placed on the
    well lattice built from the reliable ones (when a lattice centre lies within
    ``NEAR`` x diameter of their median position), else on their own midpoint.
    """
    rows = []
    for c in tracks:
        x0, x1 = np.percentile(c.x, [0.5, 99.5])
        y0, y1 = np.percentile(c.y, [0.5, 99.5])
        rows.append({"uid": c.uid, "mx": (x0 + x1) / 2, "my": (y0 + y1) / 2,
                     "ex": x1 - x0, "ey": y1 - y0,
                     "medx": float(np.median(c.x)), "medy": float(np.median(c.y))})
    T = pd.DataFrame(rows).set_index("uid")
    if T.empty:
        return pd.DataFrame(columns=["cx", "cy", "radius", "well_centre_source"])
    D = float(diameter) if diameter and diameter > 0 else \
        float(np.percentile(np.maximum(T.ex, T.ey), 95))
    rel = (T.ex >= reliable_frac * D) & (T.ey >= reliable_frac * D)
    lx = _lattice_axis(T.loc[rel, "mx"].to_numpy(), T["medx"].to_numpy(), D)
    ly = _lattice_axis(T.loc[rel, "my"].to_numpy(), T["medy"].to_numpy(), D)
    cx, cy = T["mx"].to_numpy().copy(), T["my"].to_numpy().copy()
    src = np.where(rel, "own extent", "own midpoint").astype(object)
    use = ~rel.to_numpy() & np.isfinite(lx) & np.isfinite(ly)
    near = np.hypot(lx - T["medx"].to_numpy(), ly - T["medy"].to_numpy()) <= NEAR * D
    use &= near
    cx[use], cy[use] = lx[use], ly[use]
    src[use] = "lattice"
    return pd.DataFrame({"cx": cx, "cy": cy, "radius": D / 2, "well_centre_source": src},
                        index=T.index)


# ==========================================================================
# Everything a recording needs before its tracks become metrics
# ==========================================================================
@dataclass
class RecordingSettings:
    threshold: float                         # movement speed threshold
    threshold_info: dict                     # includes "frame_interval" and "step_length"
    flip_y: bool
    angle_medians: dict
    wells: dict                              # uid -> (cx, cy, radius, source)
    spans: dict                              # source -> (t0, t1, f0, f1)

    def summary(self) -> dict:
        d = {k: v for k, v in self.threshold_info.items() if k != "turn_table"}
        d["body_angle_flip_y"] = self.flip_y
        d["body_angle_medians"] = self.angle_medians
        return d


def recording_settings(tracks: list[CleanTrack], cfg: TrackConfig) -> RecordingSettings:
    thr, info = movement_threshold(tracks, cfg)
    flip, med = False, {}
    if cfg.body_angle_convention == "flip_y":
        flip = True
    elif cfg.body_angle_convention == "auto":
        flip, med = body_angle_convention(tracks, info["step_length"])

    by_source: dict[str, list[CleanTrack]] = {}
    for c in tracks:
        by_source.setdefault(c.source, []).append(c)
    spans = {s: (min(c.t[0] for c in cs), max(c.t[-1] for c in cs),
                 int(min(c.frames[0] for c in cs)), int(max(c.frames[-1] for c in cs)))
             for s, cs in by_source.items()}

    wells: dict = {}
    if cfg.arena == "wells":
        for cs in by_source.values():
            g = well_geometry(cs, cfg.well_diameter)
            for uid, row in g.iterrows():
                wells[uid] = (row.cx, row.cy, row.radius, row.well_centre_source)
    return RecordingSettings(threshold=thr, threshold_info=info, flip_y=flip,
                             angle_medians=med, wells=wells, spans=spans)


# ==========================================================================
# Wall zone
# ==========================================================================
def edge_width_length(cfg: TrackConfig) -> float:
    """Width of the wall zone in the length unit; 0 means the equal-area ring."""
    w = float(cfg.edge_width or 0.0)
    if w <= 0:
        return 0.0
    if cfg.edge_width_unit == "body":
        if not (cfg.body_length and cfg.body_length > 0):
            raise ValueError("edge_width is given in body lengths, so body_length "
                             "(in the length unit) must be set.")
        return w * float(cfg.body_length)
    return w


def edge_radius(cfg: TrackConfig, radius: float) -> float:
    """Inner radius of the wall zone as a fraction of the reachable radius.

    Positions with r / R above it are near the wall.  With no width set it is
    1 / sqrt(2), the ring holding half the well area; a width as wide as the
    well gives 0, so every position counts as near the wall.
    """
    w = edge_width_length(cfg)
    if w <= 0 or not (np.isfinite(radius) and radius > 0):
        return EDGE_R
    return max(0.0, 1.0 - w / float(radius))


def _keep_in_disc(q: np.ndarray, rule: str) -> np.ndarray:
    """Put positions (in units of the reachable radius) back into the unit disc:
    'slide' ends the step against the wall, 'reflect' mirrors the overshoot."""
    r = np.hypot(q[:, 0], q[:, 1])
    out = r > 1.0
    if out.any():
        target = 1.0 if rule == "slide" else np.clip(2.0 - r[out], 0.0, 1.0)
        q[out] *= (target / r[out])[:, None]
    return q


def bout_rotation_null(x: np.ndarray, y: np.ndarray, moving: np.ndarray, n: int,
                       rule: str = "slide", rng: np.random.Generator | None = None) -> np.ndarray:
    """Radial positions (frames, n) of an animal that keeps its own bouts but
    turns each one by a random angle.

    ``x`` and ``y`` are centred on the well and divided by the reachable radius;
    ``moving`` marks the moving steps (length frames - 1).  A bout is a run of
    moving steps; every step of a bout is rotated by the bout's angle, so its
    length, timing and curvature are kept and only its direction relative to the
    wall is lost.  Still steps, jitter and detection gaps leave the position
    where it is.  A step that would leave the disc slides along the wall or
    bounces off it (``rule``).
    """
    rng = rng if rng is not None else np.random.default_rng()
    n = max(1, int(n))
    dx, dy = np.diff(x), np.diff(y)
    mv = np.asarray(moving, bool)
    idx = np.flatnonzero(mv)
    start = mv & ~np.r_[False, mv[:-1]]
    q = _keep_in_disc(np.tile([float(x[0]), float(y[0])], (n, 1)), "slide")
    states = np.empty((idx.size + 1, n, 2))
    states[0] = q
    c = s = np.ones(n)
    for j, i in enumerate(idx):
        if start[i]:
            phi = rng.uniform(0.0, 2.0 * np.pi, n)
            c, s = np.cos(phi), np.sin(phi)
        q = _keep_in_disc(q + np.column_stack([c * dx[i] - s * dy[i], s * dx[i] + c * dy[i]]), rule)
        states[j + 1] = q
    # frame f has seen every moving step i < f
    seen = np.searchsorted(idx, np.arange(x.size), side="left")
    pos = states[seen]
    return np.hypot(pos[..., 0], pos[..., 1])


def _wrap_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


__all__ = [
    "CleanTrack",
    "RecordingSettings",
    "despike",
    "clean_track",
    "smoothing_window",
    "turn_coherence_table",
    "otsu_speed_threshold",
    "movement_threshold",
    "body_angle_convention",
    "well_geometry",
    "edge_width_length",
    "edge_radius",
    "bout_rotation_null",
    "recording_settings",
    "axial_diff_deg",
    "axial_mean2_deg",
]
