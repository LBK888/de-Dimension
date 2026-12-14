"""Locomotion and biophysical metric engine.

Every metric is declared once in :data:`METRICS` with a label, a unit
expression, a category and the input columns it needs.  The UI builds its
selection tree straight from that registry, and figure captions pull their
axis labels from it -- there is no second place where a metric name is spelled
out.  The formula of every metric is written out in ``docs/METRICS.md``.

Before any metric, each track is cleaned (:mod:`somtrack.cleaning`): single-
frame detection jumps are removed, no step is taken across a detection gap, and
the movement threshold is set from the whole recording.  Headings and turns are
taken only from moving steps, so a still animal has no direction rather than a
direction of 0 deg.  ``TrackConfig.legacy_defaults()`` restores the 3.1
behaviour for comparison with older tables.

All per-track work happens on pre-computed numpy arrays held by
:class:`TrackKinematics`, so adding a metric costs one array reduction rather
than a re-walk of the coordinates.
"""

from __future__ import annotations

import math
import warnings
import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import cleaning
from .config import TrackConfig
from .io_tables import FeatureDataset, SpotDataset

# water at 25 C, used only for the Reynolds estimate
_RHO_WATER = 997.0        # kg m^-3
_MU_WATER = 8.9e-4        # Pa s


# ==========================================================================
# Registry
# ==========================================================================
@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    unit: str                      # may contain {L} and {T} placeholders
    category: str
    description: str
    requires: tuple[str, ...] = ()  # optional spot columns needed
    legacy: bool = False            # present in the ImageJ macro
    default: bool = True            # pre-ticked in the UI

    def formatted_unit(self, length_unit: str, time_unit: str) -> str:
        return self.unit.format(L=length_unit, T=time_unit)


METRICS: dict[str, MetricSpec] = {}


def _reg(*args, **kwargs) -> None:
    spec = MetricSpec(*args, **kwargs)
    METRICS[spec.name] = spec


C_BASIC = "Basic kinematics"
C_ANG = "Angular / directional"
C_BOUT = "Bout structure"
C_SHAPE = "Path geometry"
C_DIFF = "Diffusion (MSD)"
C_PERS = "Persistence & memory"
C_INT = "Intermittency (CTRW)"
C_TIME = "Activity over time"
C_DIST = "Speed distribution"
C_OSC = "Oscillation & biophysics"
C_MORPH = "Morphology / intensity"
C_POS = "Position"
C_WELL = "Position in the well"
C_QC = "Tracking quality"

# ---- basic kinematics ----------------------------------------------------
_reg("n_spots", "Track length", "spots", C_BASIC, "Number of detections in the track.", legacy=True, default=False)
_reg("duration", "Track duration", "{T}", C_BASIC, "Elapsed time from first to last detection.", legacy=True, default=False)
_reg("avg_velocity", "Mean speed", "{L}/{T}", C_BASIC, "Mean speed over all valid steps, pauses and detection jitter included; distance_rate and speed_moving_mean separate the two.", legacy=True, default=False)
_reg("std_velocity", "Speed SD", "{L}/{T}", C_BASIC, "SD of speed over all valid steps.", legacy=True, default=False)
_reg("avg_acce", "Mean acceleration", "{L}/{T}^2", C_BASIC, "Mean signed tangential acceleration; close to zero by construction, use accel_abs_mean.", legacy=True, default=False)
_reg("std_acce", "Acceleration SD", "{L}/{T}^2", C_BASIC, "SD of the signed tangential acceleration.", legacy=True, default=False)
_reg("accum_distance", "Path length", "{L}", C_BASIC, "Total distance over valid steps; grows with track duration.", legacy=True, default=False)
_reg("distance_rate", "Distance per time", "{L}/{T}", C_BASIC, "Path length of moving steps per unit of valid recording time.")
_reg("speed_moving_mean", "Speed while moving", "{L}/{T}", C_BASIC, "Mean speed over moving steps.")
_reg("speed_moving_sd", "Speed SD while moving", "{L}/{T}", C_BASIC, "SD of speed over moving steps.")
_reg("accel_abs_mean", "Mean |acceleration|", "{L}/{T}^2", C_BASIC, "Mean unsigned change in speed between two steps, at least one of them moving.")

# ---- angular -------------------------------------------------------------
_reg("avg_angv", "Mean angular velocity", "deg/{T}", C_ANG, "Mean signed turning rate between consecutive moving steps; near zero unless the animal circles.", legacy=True, default=False)
_reg("std_angv", "Angular velocity SD", "deg/{T}", C_ANG, "SD of the turning rate between consecutive moving steps.", legacy=True, default=False)
_reg("avg_angacc", "Mean angular acceleration", "deg/{T}^2", C_ANG, "Mean change in turning rate over three consecutive moving steps.", legacy=True, default=False)
_reg("std_angacc", "Angular acceleration SD", "deg/{T}^2", C_ANG, "SD of angular acceleration.", legacy=True, default=False)
_reg("avg_meander", "Mean absolute meander", "deg/{L}", C_ANG, "Mean |turn| per unit path over pairs of consecutive moving steps (curvature).", legacy=True)
_reg("std_meander", "Meander SD", "deg/{L}", C_ANG, "SD of turning per unit path length.", legacy=True)
_reg("mean_heading", "Mean heading", "deg", C_ANG, "Circular mean of moving-step headings.", default=False)
_reg("heading_R", "Directional concentration R", "0-1", C_ANG, "Mean resultant length of moving-step headings; 1 = perfectly straight bearing.")
_reg("heading_circ_sd", "Heading circular SD", "deg", C_ANG, "Circular standard deviation of moving-step headings.")
_reg("rayleigh_p", "Rayleigh p (directionality)", "p", C_ANG, "Rayleigh test against a uniform heading distribution.", default=False)
_reg("turn_abs_mean", "Mean |turn angle|", "deg", C_ANG, "Mean |heading change| between consecutive moving steps.")
_reg("turn_sd", "Turn-angle SD", "deg", C_ANG, "SD of the signed heading change between consecutive moving steps.")
_reg("turn_bias", "Turn bias (L/R)", "deg", C_ANG, "Mean signed turn; non-zero indicates a circling bias.")
_reg("turn_kurtosis", "Turn-angle kurtosis", "-", C_ANG, "Peakedness of the turn distribution; high = long straight runs with rare sharp turns.")
_reg("turn_entropy", "Turn-angle entropy", "bits", C_ANG, "Shannon entropy of the binned turn distribution; low = stereotyped turning.")

# ---- bout structure ------------------------------------------------------
_reg("bout_displacement_mean", "Bout displacement", "{L}", C_BOUT, "Mean straight-line distance from the start to the end of a bout.")
_reg("bout_peak_speed_mean", "Bout peak speed", "{L}/{T}", C_BOUT, "Mean of the highest step speed within each bout.")
_reg("bout_disp_p90", "Large-bout displacement (P90)", "{L}", C_BOUT, "90th percentile of bout displacement: how far the larger bouts carry the animal.")
_reg("bout_peak_speed_p90", "Large-bout peak speed (P90)", "{L}/{T}", C_BOUT, "90th percentile of the per-bout peak speed.")
_reg("ibi_median", "Inter-bout interval", "{T}", C_BOUT, "Median time from one bout start to the next, when no detection gap lies between them.")
_reg("ibi_cv", "Inter-bout interval CV", "-", C_BOUT, "Coefficient of variation of the inter-bout intervals.")
_reg("ibi_burstiness", "Inter-bout burstiness", "-1..1", C_BOUT, "(SD - mean) / (SD + mean) of the inter-bout intervals; > 0 = bouts come in clusters.")
_reg("reorient_abs_mean", "Bout-to-bout reorientation", "deg", C_BOUT, "Mean |change in bout heading| from one bout to the next.")
_reg("reorient_bias", "Reorientation bias", "-1..1", C_BOUT, "(positive - negative) / all bout-to-bout reorientations; with y pointing down the image, positive = clockwise on screen.")
_reg("bout_heading_R", "Bout heading concentration R", "0-1", C_BOUT, "Mean resultant length of bout headings (start-to-end direction of each bout).")
_reg("turn_frac", "Turning-bout fraction", "0-1", C_BOUT, "Share of reorientations between clearly displacing bouts that exceed the turn threshold.")
_reg("turn_chain_same", "Turn chaining", "0-1", C_BOUT, "Of consecutive turn pairs, the share turning the same way; 0.5 = no chaining.")
_reg("laterality_abs", "Turn laterality", "0-1", C_BOUT, "|turns one way - turns the other way| / turns, between clearly displacing bouts; 0 = balanced.")

# ---- path geometry -------------------------------------------------------
_reg("net_displacement", "Net displacement", "{L}", C_SHAPE, "Straight-line distance from first to last position.")
_reg("straightness", "Straightness index", "0-1", C_SHAPE, "Net displacement / path length (confinement ratio).")
_reg("tortuosity", "Tortuosity", "-", C_SHAPE, "Path length / net displacement.", default=False)
_reg("sinuosity", "Sinuosity", "{L}^-0.5", C_SHAPE, "Bovet & Benhamou sinuosity index of the correlated random walk.")
_reg("radius_gyration", "Radius of gyration", "{L}", C_SHAPE, "RMS distance of the track from its own centroid.")
_reg("hull_area", "Convex hull area", "{L}^2", C_SHAPE, "Area explored, as the convex hull of all positions.")
_reg("hull_perimeter", "Convex hull perimeter", "{L}", C_SHAPE, "Perimeter of the explored area.", default=False)
_reg("exploration_ratio", "Exploration ratio", "-", C_SHAPE, "Hull area / (pi * Rg^2); 1 = isotropic filling, <1 = elongated or reused path.")
_reg("bbox_aspect", "Bounding-box aspect", "-", C_SHAPE, "Long/short axis ratio of the PCA-aligned bounding box.")
_reg("fractal_dimension", "Katz fractal dimension", "-", C_SHAPE, "Path complexity; 1 = straight line, higher = more convoluted.")

# ---- diffusion -----------------------------------------------------------
_reg("msd_alpha", "MSD anomalous exponent", "-", C_DIFF, "Slope of log MSD vs log lag: 1 = Brownian, >1 super-diffusive, <1 confined.")
_reg("msd_D", "Generalised diffusion coefficient", "{L}^2/{T}^a", C_DIFF, "Prefactor of the MSD power-law fit.")
_reg("msd_r2", "MSD fit R^2", "-", C_DIFF, "Goodness of the MSD power-law fit; low values invalidate alpha and D.", default=False)

# ---- persistence ---------------------------------------------------------
_reg("dir_autocorr_time", "Directional correlation time", "{T}", C_PERS, "Lag at which <cos(delta heading)> between moving steps falls to 1/e.")
_reg("persistence_length", "Persistence length", "{L}", C_PERS, "Directional correlation time x speed while moving.")
_reg("vel_autocorr_time", "Speed correlation time", "{T}", C_PERS, "Lag at which the speed autocorrelation falls to 1/e.", default=False)
_reg("speed_hurst", "Speed Hurst exponent (DFA)", "-", C_PERS, "Detrended fluctuation exponent of the speed series; >0.5 = persistent bursts.")

# ---- intermittency -------------------------------------------------------
_reg("avg_haltT", "Mean halt duration", "{T}", C_INT, "Mean pause duration, under its v1.2 name; same as mean_pause_duration.", legacy=True, default=False)
_reg("std_haltT", "Halt duration SD", "{T}", C_INT, "SD of pause duration.", legacy=True, default=False)
_reg("fraction_moving", "Fraction of time moving", "0-1", C_INT, "Share of valid recording time spent in moving steps.")
_reg("bout_rate", "Bout rate", "1/{T}", C_INT, "Bouts (runs of consecutive moving steps) per unit of valid recording time.")
_reg("stop_frequency", "Stop frequency", "1/{T}", C_INT, "Number of move-to-pause transitions per unit time.", default=False)
_reg("mean_run_duration", "Mean run duration", "{T}", C_INT, "Mean length of an uninterrupted moving bout.")
_reg("mean_pause_duration", "Mean pause duration", "{T}", C_INT, "Mean length of an uninterrupted pause bout.", default=False)
_reg("halt_duration_median", "Median halt between bouts", "{T}", C_INT, "Median duration of the pauses lying between two bouts, without a detection gap.")
_reg("burstiness", "Burstiness B", "-1..1", C_INT, "Goh-Barabasi burstiness of run durations; >0 = bursty, <0 = regular.")
_reg("memory_coefficient", "CTRW memory M", "-1..1", C_INT, "Lag-1 correlation of consecutive run durations.", default=False)

# ---- activity over time --------------------------------------------------
_reg("activity_late_early_log", "Late vs early activity", "ln", C_TIME, "log((late + 0.005) / (early + 0.005)) of the fraction moving in the second vs first half of the recording.")
_reg("activity_bin_cv", "Activity variability over time", "-", C_TIME, "CV across time bins (activity_bin, 60 s by default) of moving distance per valid time.")
_reg("longest_rest", "Longest rest", "{T}", C_TIME, "Longest run of valid non-moving steps.")
_reg("long_rest_frac", "Long-rest fraction", "0-1", C_TIME, "Share of valid time spent in rests of at least long_rest_time (5 s by default).")

# ---- speed distribution --------------------------------------------------
_reg("speed_max", "Peak speed", "{L}/{T}", C_DIST, "95th-percentile speed, robust to tracking spikes.")
_reg("speed_cv", "Speed CV", "-", C_DIST, "Coefficient of variation of speed.")
_reg("speed_skew", "Speed skewness", "-", C_DIST, "Asymmetry of the speed distribution.", default=False)
_reg("accel_rms", "RMS acceleration", "{L}/{T}^2", C_DIST, "Root-mean-square tangential acceleration (effort proxy).")
_reg("jerk_rms", "RMS jerk", "{L}/{T}^3", C_DIST, "Root-mean-square rate of change of acceleration (smoothness proxy).")

# ---- oscillation / biophysics -------------------------------------------
_reg("beat_frequency", "Turning beat frequency", "1/{T}", C_OSC, "Dominant frequency of the angular-velocity series (tail/cilia beat proxy).")
_reg("beat_power_ratio", "Beat spectral purity", "0-1", C_OSC, "Power at the dominant frequency / total power; high = regular rhythmic beating.")
_reg("speed_dominant_freq", "Speed oscillation frequency", "1/{T}", C_OSC, "Dominant frequency of the speed series (stroke cycle proxy).", default=False)
_reg("lateral_amplitude", "Lateral oscillation amplitude", "{L}", C_OSC, "RMS deviation of the path from its smoothed centre line.")
_reg("strouhal", "Strouhal number", "-", C_OSC, "f x 2A / U; efficient undulatory swimming sits near 0.2-0.4.")
_reg("reynolds", "Reynolds number", "-", C_OSC, "rho x U x L / mu in water at 25 C; needs a body-length column or estimated diameter.", requires=("body_length",))
_reg("speed_bodylengths", "Speed in body lengths", "BL/{T}", C_OSC, "Speed while moving, normalised by body length.", requires=("body_length",))

# ---- position ------------------------------------------------------------
_reg("avg_X", "Mean X (relative)", "{L}", C_POS, "Mean X position relative to the track's own minimum.", legacy=True, default=False)
_reg("avg_Y", "Mean Y (relative)", "{L}", C_POS, "Mean Y position relative to the track's own minimum.", legacy=True, default=False)
_reg("XYdispersion", "XY dispersion", "{L}", C_POS, "Geometric mean of the X and Y positional SDs.", legacy=True)

# ---- position in the well (TrackConfig.arena = "wells") -------------------
_reg("edge_frac", "Time near the wall", "0-1", C_WELL, "Share of in-well detections in the outer ring near the wall: by default the ring holding half the well area (r > 0.707 R); edge_width sets a ring of fixed width instead.")
_reg("edge_frac_moving", "Wall share while moving", "0-1", C_WELL, "Share of moving steps whose midpoint lies in that outer ring.")
_reg("edge_frac_null", "Time near the wall by chance", "0-1", C_WELL, "edge_frac of the same animal with each of its bouts turned by a random angle (bout-rotation null, mean of edge_null replicates); computed when edge_null > 0.")
_reg("edge_frac_excess", "Time near the wall beyond chance", "-1..1", C_WELL, "edge_frac minus edge_frac_null: time near the wall beyond what the animal's own swimming would give if it ignored the wall.")
_reg("r_norm_mean", "Mean distance from well centre", "0-1", C_WELL, "Mean distance from the well centre, as a fraction of the well radius.")
_reg("centre_entry_rate", "Centre entries", "1/{T}", C_WELL, "Entries into the central disc (r < 0.5 R) per unit of valid time.")
_reg("well_coverage", "Well coverage", "0-1", C_WELL, "Share of the well's grid cells visited at least once.")

# ---- morphology / intensity (only when the columns exist) ---------------
_reg("avg_Area", "Mean area", "{L}^2", C_MORPH, "Mean segmented body area.", requires=("area",), legacy=True)
_reg("std_Area", "Area SD", "{L}^2", C_MORPH, "SD of body area (shape change / rotation proxy).", requires=("area",), legacy=True)
_reg("avg_Major", "Mean major axis", "{L}", C_MORPH, "Mean fitted-ellipse major axis.", requires=("major",), legacy=True)
_reg("std_Major", "Major axis SD", "{L}", C_MORPH, "SD of the major axis.", requires=("major",), legacy=True)
_reg("avg_Minor", "Mean minor axis", "{L}", C_MORPH, "Mean fitted-ellipse minor axis.", requires=("minor",), legacy=True)
_reg("std_Minor", "Minor axis SD", "{L}", C_MORPH, "SD of the minor axis.", requires=("minor",), legacy=True)
_reg("aspect_ratio", "Body aspect ratio", "-", C_MORPH, "Major / minor axis; elongation of the body.", requires=("major", "minor"))
_reg("aspect_ratio_cv", "Aspect ratio CV", "-", C_MORPH, "Variability of elongation, i.e. body deformation during swimming.", requires=("major", "minor"))
_reg("avg_AngleP", "Mean body orientation", "deg", C_MORPH, "Circular mean of the fitted-ellipse orientation.", requires=("angle",), legacy=True, default=False)
_reg("std_AngleP", "Body orientation circular SD", "deg", C_MORPH, "Circular SD of body orientation.", requires=("angle",), legacy=True)
_reg("avg_drift", "Mean yaw drift", "deg", C_MORPH, "Mean axial angle (0-90 deg) between body axis and direction of travel over moving steps.", requires=("angle",), legacy=True)
_reg("std_drift", "Yaw drift SD", "deg", C_MORPH, "SD of the body-axis / travel-direction angle.", requires=("angle",), legacy=True)
_reg("avg_Intnsty", "Mean intensity", "a.u.", C_MORPH, "Mean particle intensity.", requires=("intensity_mean",), legacy=True)
_reg("std_Intnsty", "Intensity SD", "a.u.", C_MORPH, "SD of particle intensity.", requires=("intensity_mean",), legacy=True)
_reg("avg_estZ", "Mean focus index", "0-1", C_MORPH, "Per-track normalised intensity SD; a relative depth-of-focus proxy, not a calibrated Z.", requires=("intensity_std",), legacy=True)
_reg("std_estZ", "Focus index SD", "0-1", C_MORPH, "Variability of the focus index, i.e. vertical excursion proxy.", requires=("intensity_std",), legacy=True)
_reg("rest_major", "Resting body length", "{L}", C_MORPH, "Median major axis over resting frames.", requires=("major",))
_reg("rest_minor", "Resting body width", "{L}", C_MORPH, "Median minor axis over resting frames.", requires=("minor",))
_reg("rest_area", "Resting body area", "{L}^2", C_MORPH, "Median segmented area over resting frames.", requires=("area",))
_reg("rest_aspect", "Resting aspect ratio", "-", C_MORPH, "Median major / minor axis over resting frames.", requires=("major", "minor"))
_reg("rest_intensity", "Resting intensity", "a.u.", C_MORPH, "Median mean intensity over resting frames.", requires=("intensity_mean",))
_reg("rest_intensity_sd", "Resting intensity SD", "a.u.", C_MORPH, "Median within-object intensity SD over resting frames.", requires=("intensity_std",))

# ---- tracking quality (for filtering, not for clustering) ----------------
_reg("spike_fraction", "Despiked frames", "0-1", C_QC, "Share of detections replaced as single-frame jumps.", default=False)
_reg("gap_fraction", "Gap steps", "0-1", C_QC, "Share of steps dropped because they span a detection gap.", default=False)
_reg("detected_fraction", "Detected fraction", "0-1", C_QC, "Detections / frames of the recording (its first to last frame over all tracks).", default=False)
_reg("offwell_fraction", "Off-well detections", "0-1", C_QC, "Share of detections farther than 1.3 radii from the well centre.", default=False)


def metrics_by_category() -> dict[str, list[MetricSpec]]:
    out: dict[str, list[MetricSpec]] = {}
    for spec in METRICS.values():
        out.setdefault(spec.category, []).append(spec)
    return out


def available_metrics(spot_columns: Iterable[str]) -> list[str]:
    """Metric names whose required input columns are present."""
    have = set(spot_columns)
    if {"major"} & have:
        have.add("body_length")
    if "diameter" in have:
        have.add("body_length")
    return [n for n, s in METRICS.items() if all(r in have for r in s.requires)]



# ==========================================================================
# Small numerical helpers
# ==========================================================================
def trimmed_stats(a: np.ndarray, frac: float = 0.6) -> tuple[float, float]:
    """Mean and SD of the central ``frac`` of the ranked values.

    Faithful to the macro's ``DecileRangeArray``.  Note the SD of a trimmed
    sample is biased low; it is kept for comparability with published v1.2
    results and can be disabled via ``TrackConfig.use_trimmed_stats``.
    """
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan, np.nan
    if frac >= 1.0 or a.size < 5:
        return float(np.mean(a)), float(np.std(a))
    s = np.sort(a)
    lo = int(math.floor(s.size * (0.5 - frac / 2)))
    hi = int(math.floor(s.size * (0.5 + frac / 2))) + 1
    s = s[lo:min(hi, s.size)]
    if s.size == 0:
        return float(np.mean(a)), float(np.std(a))
    return float(np.mean(s)), float(np.std(s))


def _safe(fn: Callable, *a, **k) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = fn(*a, **k)
        return float(v) if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def wrap_pi(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def circ_mean(angles_rad: np.ndarray) -> float:
    a = angles_rad[np.isfinite(angles_rad)]
    if a.size == 0:
        return np.nan
    return float(math.atan2(np.mean(np.sin(a)), np.mean(np.cos(a))))


def circ_R(angles_rad: np.ndarray) -> float:
    a = angles_rad[np.isfinite(angles_rad)]
    if a.size == 0:
        return np.nan
    return float(math.hypot(np.mean(np.cos(a)), np.mean(np.sin(a))))


def circ_sd(angles_rad: np.ndarray) -> float:
    R = circ_R(angles_rad)
    if not np.isfinite(R) or R <= 0:
        return np.nan
    return float(math.sqrt(-2.0 * math.log(min(R, 1.0))))


def rayleigh_p(angles_rad: np.ndarray) -> float:
    """Rayleigh test for non-uniformity (Zar 2010, eq. 27.4).

    p = exp(sqrt(1 + 4n + 4(n^2 - Rn^2)) - (1 + 2n)), with Rn = n * R the length
    of the resultant vector.  3.2 and earlier put Z = n R^2 in place of Rn, which
    made p far too large (n = 100, R = 0.30 gave p = 0.44 instead of 1e-4).
    """
    a = angles_rad[np.isfinite(angles_rad)]
    n = a.size
    if n < 3:
        return np.nan
    R = circ_R(a)
    Rn = n * R
    p = math.exp(math.sqrt(1 + 4 * n + 4 * (n * n - Rn * Rn)) - (1 + 2 * n))
    return float(min(1.0, max(0.0, p)))


def dfa_exponent(x: np.ndarray, min_win: int = 8) -> float:
    """Detrended fluctuation analysis, order 1."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4 * min_win:
        return np.nan
    y = np.cumsum(x - x.mean())
    wins = np.unique(np.round(np.logspace(np.log10(min_win), np.log10(n // 4), 12)).astype(int))
    wins = wins[wins >= min_win]
    if wins.size < 4:
        return np.nan
    F = []
    for w in wins:
        m = n // w
        seg = y[: m * w].reshape(m, w)
        tt = np.arange(w)
        # least-squares detrend of every segment at once
        A = np.vstack([tt, np.ones_like(tt)]).T
        coef, *_ = np.linalg.lstsq(A, seg.T, rcond=None)
        resid = seg.T - A @ coef
        F.append(math.sqrt(np.mean(resid ** 2)))
    F = np.asarray(F)
    ok = np.isfinite(F) & (F > 0)
    if ok.sum() < 4:
        return np.nan
    slope = np.polyfit(np.log(wins[ok]), np.log(F[ok]), 1)[0]
    return float(slope)


def dominant_frequency(x: np.ndarray, fs: float) -> tuple[float, float]:
    """Dominant frequency and its share of total power, via a periodogram."""
    x = x[np.isfinite(x)]
    if x.size < 16 or fs <= 0:
        return np.nan, np.nan
    x = x - x.mean()
    if not np.any(x):
        return np.nan, np.nan
    win = np.hanning(x.size)
    spec = np.abs(np.fft.rfft(x * win)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    if spec.size < 3:
        return np.nan, np.nan
    spec[0] = 0.0                                   # drop DC
    total = spec.sum()
    if total <= 0:
        return np.nan, np.nan
    k = int(np.argmax(spec))
    return float(freqs[k]), float(spec[k] / total)


def autocorr_time(x: np.ndarray, dt: float) -> float:
    """Lag at which the autocorrelation first drops below 1/e."""
    x = x[np.isfinite(x)]
    n = x.size
    if n < 8:
        return np.nan
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom <= 0:
        return np.nan
    max_lag = max(2, n // 2)
    ac = np.array([np.dot(x[: n - k], x[k:]) / denom for k in range(max_lag)])
    below = np.flatnonzero(ac < 1 / math.e)
    if below.size == 0:
        return float(max_lag * dt)
    k = below[0]
    if k == 0:
        return 0.0
    # linear interpolation between the bracketing lags
    a0, a1 = ac[k - 1], ac[k]
    frac = (a0 - 1 / math.e) / max(a0 - a1, 1e-12)
    return float((k - 1 + frac) * dt)


def _bouts(mask: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Durations of consecutive True runs in ``mask``, weighted by ``dt``."""
    if mask.size == 0:
        return np.array([])
    idx = np.flatnonzero(np.diff(mask.astype(np.int8)) != 0) + 1
    segments = np.split(np.arange(mask.size), idx)
    return np.array([dt[s].sum() for s in segments if mask[s[0]]])


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) indices of consecutive True runs."""
    m = np.asarray(mask, bool).astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _on_frame_grid(values: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Place per-step values on a grid of frames (NaN where no step starts)."""
    f0 = int(frames[0])
    out = np.full(int(frames[-1]) - f0 + 1, np.nan)
    out[frames[: values.size].astype(np.int64) - f0] = values
    return out


def _nan_lag_corr(x: np.ndarray, kernel: Callable[[np.ndarray, np.ndarray], np.ndarray],
                  dt: float, min_pairs: int = 10) -> float:
    """First lag (in time) at which a NaN-aware correlation drops below 1/e.

    ``kernel(a, b)`` returns the per-pair correlation term for the values at
    lag 0 and lag L.  Lags are taken on the frame grid, so a detection gap is
    a gap in time rather than a shortcut.
    """
    n = x.size
    max_lag = max(2, n // 2)
    prev = 1.0
    for L in range(1, max_lag):
        a, b = x[:-L], x[L:]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < min_pairs:
            return np.nan
        c = float(np.mean(kernel(a[ok], b[ok])))
        if c < 1 / math.e:
            frac = (prev - 1 / math.e) / max(prev - c, 1e-12)
            return float((L - 1 + frac) * dt)
        prev = c
    return float(max_lag * dt)


# ==========================================================================
# Per-track kinematics
# ==========================================================================
@dataclass
class TrackKinematics:
    """All derived arrays for one cleaned track, computed once."""

    t: np.ndarray            # calibrated time, n
    x: np.ndarray            # calibrated, despiked position, n
    y: np.ndarray
    dt: np.ndarray           # n-1
    dx: np.ndarray
    dy: np.ndarray
    step: np.ndarray         # n-1, NaN across a detection gap
    speed: np.ndarray        # n-1, NaN across a detection gap
    heading: np.ndarray      # n-1, radians; NaN where the step is not moving (3.2)
    turn: np.ndarray         # n-2, radians, wrapped; NaN unless both steps have a heading
    ang_vel: np.ndarray      # n-2, deg / time
    ang_acc: np.ndarray      # n-3, deg / time^2
    accel: np.ndarray        # n-2
    jerk: np.ndarray         # n-3
    cumdist: np.ndarray      # n-1
    moving: np.ndarray       # n-1, bool
    halt_threshold: float
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    frames: np.ndarray | None = None      # n, integer frame index
    valid: np.ndarray | None = None       # n-1, step joins consecutive frames
    spike: np.ndarray | None = None       # n, detection replaced by the despiker
    frame_dt: float = np.nan              # time per frame
    flip_y_angle: bool = False            # body-angle column counts y upwards
    use_frame_grid: bool = True           # lags on the frame grid (3.2) or by index

    @property
    def n(self) -> int:
        return self.t.size

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.n > 1 else 0.0

    @property
    def mean_dt(self) -> float:
        if np.isfinite(self.frame_dt) and self.frame_dt > 0:
            return float(self.frame_dt)
        return float(np.nanmedian(self.dt)) if self.dt.size else np.nan

    @property
    def fs(self) -> float:
        m = self.mean_dt
        return 1.0 / m if m and np.isfinite(m) and m > 0 else np.nan

    @property
    def step_threshold(self) -> float:
        """The movement threshold as a step length."""
        return float(self.halt_threshold * self.mean_dt)


def kinematics_from_clean(c: cleaning.CleanTrack, cfg: TrackConfig, halt_threshold: float,
                          frame_dt: float = np.nan, flip_y_angle: bool = False) -> TrackKinematics:
    x, y, t = c.x, c.y, c.t
    valid = c.valid
    dt = np.diff(t).astype(float)
    dt[~valid] = np.nan
    dx, dy = np.diff(x), np.diff(y)
    step = np.hypot(dx, dy)
    step[~valid] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = step / dt
    # Centroids move in whole-pixel steps, so steps exactly at the threshold are
    # common; the relative tolerance keeps "step > threshold" independent of the
    # units and of rounding in dt.
    with np.errstate(invalid="ignore"):
        moving = valid & (speed > halt_threshold * (1 + 1e-9))

    heading = np.arctan2(dy, dx)
    heading[~(moving if cfg.angles_from_moving_only else valid)] = np.nan
    turn = wrap_pi(np.diff(heading))

    dt_mid = 0.5 * (dt[:-1] + dt[1:]) if dt.size > 1 else np.array([])
    ang_vel = np.degrees(turn) / dt_mid if dt_mid.size else np.array([])
    accel = np.diff(speed) / dt_mid if dt_mid.size else np.array([])
    if ang_vel.size > 1:
        dt_mid2 = 0.5 * (dt_mid[:-1] + dt_mid[1:])
        ang_acc = np.diff(ang_vel) / dt_mid2
        jerk = np.diff(accel) / dt_mid2
    else:
        ang_acc = np.array([])
        jerk = np.array([])

    return TrackKinematics(
        t=t, x=x, y=y, dt=dt, dx=dx, dy=dy, step=step, speed=speed,
        heading=heading, turn=turn, ang_vel=ang_vel, ang_acc=ang_acc,
        accel=accel, jerk=jerk, cumdist=np.cumsum(np.nan_to_num(step)),
        moving=moving, halt_threshold=halt_threshold, extras=c.extras,
        frames=c.frames, valid=valid, spike=c.spike,
        frame_dt=frame_dt if np.isfinite(frame_dt) else float(cfg.frame_interval),
        flip_y_angle=flip_y_angle, use_frame_grid=bool(cfg.max_step_frames),
    )


def build_kinematics(
    sub: pd.DataFrame, cfg: TrackConfig, halt_threshold: float | None = None
) -> TrackKinematics:
    """Kinematics of one track on its own (no recording-level settings)."""
    c = cleaning.clean_track(sub, cfg)
    if halt_threshold is None:
        halt_threshold, info = cleaning.movement_threshold([c], cfg)
        frame_dt = info["frame_interval"]
    else:
        frame_dt = cleaning.frame_duration([c], cfg)
    return kinematics_from_clean(c, cfg, halt_threshold, frame_dt,
                                 cfg.body_angle_convention == "flip_y")


def auto_halt_threshold(spots: pd.DataFrame, cfg: TrackConfig) -> float:
    """The movement speed threshold for a whole spot table (see cleaning.movement_threshold)."""
    tracks = [cleaning.clean_track(sub, cfg, uid)
              for uid, sub in spots.groupby("uid", observed=True, sort=False) if len(sub) >= 3]
    thr, _ = cleaning.movement_threshold(tracks, cfg)
    return thr


# ==========================================================================
# Metric computation
# ==========================================================================
def _compute_one(k: TrackKinematics, cfg: TrackConfig, wanted: set[str],
                 span: tuple | None = None, well: tuple | None = None,
                 seed: int = 0) -> dict[str, float]:
    r: dict[str, float] = {}
    tf = cfg.trim_fraction if cfg.use_trimmed_stats else 1.0
    put = r.__setitem__
    nev = max(1, int(cfg.min_events))

    def want(*names: str) -> bool:
        return any(n in wanted for n in names)

    valid = k.valid if k.valid is not None else np.isfinite(k.step)
    moving = k.moving
    dtv = np.where(valid, np.nan_to_num(k.dt), 0.0)
    t_valid = float(dtv.sum())

    # ---------- basic ----------
    put("n_spots", float(k.n))
    put("duration", k.duration)
    m, s = trimmed_stats(k.speed, tf)
    put("avg_velocity", m); put("std_velocity", s)
    m, s = trimmed_stats(k.accel, tf)
    put("avg_acce", m); put("std_acce", s)
    put("accum_distance", float(np.nansum(k.step)))
    put("distance_rate", float(np.nansum(k.step[moving]) / t_valid) if t_valid > 0 else np.nan)
    sp_m = k.speed[moving]
    put("speed_moving_mean", float(sp_m.mean()) if sp_m.size else np.nan)
    put("speed_moving_sd", float(sp_m.std(ddof=1)) if sp_m.size > 1 else np.nan)
    acc_mask = (moving[:-1] | moving[1:]) & np.isfinite(k.accel) if k.accel.size else np.array([], bool)
    put("accel_abs_mean", float(np.mean(np.abs(k.accel[acc_mask]))) if acc_mask.any() else np.nan)
    U = r["speed_moving_mean"]

    # ---------- angular ----------
    m, s = trimmed_stats(k.ang_vel, tf)
    put("avg_angv", m); put("std_angv", s)
    m, s = trimmed_stats(k.ang_acc, tf)
    put("avg_angacc", m); put("std_angacc", s)

    turn = k.turn[np.isfinite(k.turn)]
    enough_turns = turn.size >= nev
    # meander = turn per unit distance travelled over the same two steps
    if k.turn.size and k.step.size > 1:
        seg = k.step[:-1] + k.step[1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            meander = np.degrees(k.turn) / seg
        m, s = trimmed_stats(np.abs(meander), tf) if enough_turns else (np.nan, np.nan)
    else:
        m = s = np.nan
    put("avg_meander", m); put("std_meander", s)

    hd = k.heading[np.isfinite(k.heading)]
    put("mean_heading", math.degrees(circ_mean(hd)) if hd.size else np.nan)
    put("heading_R", circ_R(hd))
    put("heading_circ_sd", math.degrees(circ_sd(hd)) if hd.size else np.nan)
    put("rayleigh_p", rayleigh_p(hd))
    td = np.degrees(turn)
    put("turn_abs_mean", float(np.mean(np.abs(td))) if enough_turns else np.nan)
    put("turn_sd", float(np.std(td, ddof=1)) if enough_turns and td.size > 1 else np.nan)
    put("turn_bias", math.degrees(circ_mean(turn)) if enough_turns else np.nan)
    if enough_turns and turn.size > 3:
        sd = td.std()
        put("turn_kurtosis", float(np.mean(((td - td.mean()) / sd) ** 4) - 3.0) if sd > 0 else np.nan)
        hist, _ = np.histogram(td, bins=18, range=(-180, 180))
        p = hist[hist > 0] / hist.sum()
        put("turn_entropy", float(-(p * np.log2(p)).sum()))
    else:
        put("turn_kurtosis", np.nan); put("turn_entropy", np.nan)

    # ---------- bouts and pauses ----------
    bs, be = _runs(moving)
    _bout_metrics(k, cfg, r, bs, be, t_valid, nev)
    ps, pe = _runs(valid & ~moving)
    pauses = np.array([dtv[a:b].sum() for a, b in zip(ps, pe)])
    runs = np.array([dtv[a:b].sum() for a, b in zip(bs, be)])

    # ---------- path geometry ----------
    net = float(math.hypot(k.x[-1] - k.x[0], k.y[-1] - k.y[0])) if k.n > 1 else 0.0
    path = float(np.nansum(k.step))
    put("net_displacement", net)
    put("straightness", net / path if path > 0 else np.nan)
    put("tortuosity", path / net if net > 0 else np.nan)

    mean_step = float(np.nanmean(k.step[moving])) if moving.any() else np.nan
    if turn.size > 2 and np.isfinite(mean_step) and mean_step > 0:
        put("sinuosity", float(1.18 * np.std(turn) / math.sqrt(mean_step)))
    else:
        put("sinuosity", np.nan)

    cx, cy = k.x.mean(), k.y.mean()
    rg = float(math.sqrt(np.mean((k.x - cx) ** 2 + (k.y - cy) ** 2)))
    put("radius_gyration", rg)

    hull_area = hull_per = np.nan
    if want("hull_area", "hull_perimeter", "exploration_ratio") and k.n >= 3:
        try:
            from scipy.spatial import ConvexHull

            h = ConvexHull(np.column_stack([k.x, k.y]))
            hull_area, hull_per = float(h.volume), float(h.area)
        except Exception:
            pass
    put("hull_area", hull_area); put("hull_perimeter", hull_per)
    put("exploration_ratio",
        hull_area / (math.pi * rg * rg) if (np.isfinite(hull_area) and rg > 0) else np.nan)

    if k.n >= 3:
        pts = np.column_stack([k.x - cx, k.y - cy])
        cov = np.cov(pts.T)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        put("bbox_aspect", float(math.sqrt(ev[0] / ev[1])) if ev[1] > 1e-12 else np.nan)
    else:
        put("bbox_aspect", np.nan)

    n_steps = int(np.isfinite(k.step).sum())
    if path > 0 and n_steps > 1:
        d_max = float(np.max(np.hypot(k.x - k.x[0], k.y - k.y[0])))
        nn = float(n_steps)
        put("fractal_dimension",
            float(math.log10(nn) / (math.log10(nn) + math.log10(max(d_max, 1e-12) / path)))
            if d_max > 0 and abs(math.log10(nn) + math.log10(d_max / path)) > 1e-9 else np.nan)
    else:
        put("fractal_dimension", np.nan)

    # ---------- MSD ----------
    a, D, r2 = _msd_fit(k, cfg.msd_max_lag_fraction)
    put("msd_alpha", a); put("msd_D", D); put("msd_r2", r2)

    # ---------- persistence ----------
    dtm = k.mean_dt
    grid = k.use_frame_grid and k.frames is not None
    if hd.size > 8 and np.isfinite(dtm) and want("dir_autocorr_time", "persistence_length"):
        hg = _on_frame_grid(k.heading, k.frames) if grid else k.heading
        put("dir_autocorr_time", _nan_lag_corr(hg, lambda a, b: np.cos(b - a), dtm))
    else:
        put("dir_autocorr_time", np.nan)
    put("persistence_length",
        r["dir_autocorr_time"] * U if np.isfinite(r["dir_autocorr_time"]) and np.isfinite(U) else np.nan)
    sp = k.speed[np.isfinite(k.speed)]
    if sp.size >= 8 and np.isfinite(dtm) and sp.var() > 0 and want("vel_autocorr_time"):
        sg = _on_frame_grid(k.speed, k.frames) if grid else k.speed
        mu, var = float(sp.mean()), float(sp.var())
        put("vel_autocorr_time", _nan_lag_corr(sg, lambda a, b: (a - mu) * (b - mu) / var, dtm))
    else:
        put("vel_autocorr_time", np.nan)
    put("speed_hurst", dfa_exponent(k.speed) if want("speed_hurst") else np.nan)

    # ---------- intermittency ----------
    put("fraction_moving", float(dtv[moving].sum() / t_valid) if t_valid > 0 else np.nan)
    n_stops = int(np.count_nonzero(moving[:-1] & valid[1:] & ~moving[1:]))
    put("stop_frequency", n_stops / t_valid if t_valid > 0 else np.nan)
    put("bout_rate", bs.size / t_valid if t_valid > 0 else np.nan)
    put("mean_run_duration", float(runs.mean()) if runs.size else np.nan)
    put("mean_pause_duration", float(pauses.mean()) if pauses.size else 0.0)

    if runs.size > 2:
        mu, sd = runs.mean(), runs.std()
        put("burstiness", float((sd - mu) / (sd + mu)) if (sd + mu) > 0 else np.nan)
        if runs.size > 3:
            a1, a2 = runs[:-1], runs[1:]
            denom = a1.std() * a2.std()
            put("memory_coefficient",
                float(np.mean((a1 - a1.mean()) * (a2 - a2.mean())) / denom) if denom > 0 else np.nan)
        else:
            put("memory_coefficient", np.nan)
    else:
        put("burstiness", np.nan); put("memory_coefficient", np.nan)

    put("avg_haltT", float(pauses.mean()) if pauses.size else 0.0)
    put("std_haltT", float(pauses.std()) if pauses.size else 0.0)

    # ---------- activity over time ----------
    _time_course(k, cfg, r, valid, moving, dtv, t_valid, span, pauses)

    # ---------- speed distribution ----------
    if sp.size:
        put("speed_max", float(np.percentile(sp, 95)))
        put("speed_cv", float(sp.std() / sp.mean()) if sp.mean() > 0 else np.nan)
        sd = sp.std()
        put("speed_skew", float(np.mean(((sp - sp.mean()) / sd) ** 3)) if sd > 0 else np.nan)
    else:
        put("speed_max", np.nan); put("speed_cv", np.nan); put("speed_skew", np.nan)
    put("accel_rms", float(np.sqrt(np.nanmean(k.accel ** 2))) if np.isfinite(k.accel).any() else np.nan)
    put("jerk_rms", float(np.sqrt(np.nanmean(k.jerk ** 2))) if np.isfinite(k.jerk).any() else np.nan)

    # ---------- oscillation ----------
    fs = k.fs
    # a valid but still step pair does not turn: 0 for the spectrum, gaps stay out
    av = k.ang_vel.copy()
    if av.size:
        still_pair = valid[:-1] & valid[1:] & ~np.isfinite(av)
        av[still_pair] = 0.0
    f_beat, purity = dominant_frequency(av, fs) if np.isfinite(fs) else (np.nan, np.nan)
    put("beat_frequency", f_beat); put("beat_power_ratio", purity)
    f_sp, _ = dominant_frequency(k.speed, fs) if np.isfinite(fs) else (np.nan, np.nan)
    put("speed_dominant_freq", f_sp)

    amp = _lateral_amplitude(k)
    put("lateral_amplitude", amp)
    put("strouhal", f_beat * 2 * amp / U
        if all(np.isfinite(v) for v in (f_beat, amp, U)) and U > 0 else np.nan)

    body_len = _body_length(k)
    if np.isfinite(body_len) and np.isfinite(U):
        # metres/second from length_unit; only micrometre and millimetre make sense here
        to_m = {"um": 1e-6, "µm": 1e-6, "mm": 1e-3, "cm": 1e-2, "m": 1.0, "nm": 1e-9}
        c = to_m.get(cfg.length_unit, 1e-6)
        put("reynolds", _RHO_WATER * (U * c) * (body_len * c) / _MU_WATER)
        put("speed_bodylengths", U / body_len if body_len > 0 else np.nan)
    else:
        put("reynolds", np.nan); put("speed_bodylengths", np.nan)

    # ---------- position ----------
    xr, yr = k.x - k.x.min(), k.y - k.y.min()
    put("avg_X", float(xr.mean())); put("avg_Y", float(yr.mean()))
    put("XYdispersion", float(math.sqrt(xr.std() * yr.std())))
    _well_metrics(k, cfg, r, valid, moving, t_valid, well, nev, seed,
                  with_null=want("edge_frac_null", "edge_frac_excess"))

    # ---------- morphology ----------
    _morphology(k, r, tf, nev)
    _rest_body(k, r, valid, moving)

    # ---------- tracking quality ----------
    put("spike_fraction", float(k.spike.mean()) if k.spike is not None and k.spike.size else np.nan)
    put("gap_fraction", float(1.0 - valid.mean()) if valid.size else np.nan)
    if span is not None and k.frames is not None:
        nf = span[3] - span[2] + 1
        put("detected_fraction", float(k.n / nf) if nf > 0 else np.nan)
    else:
        put("detected_fraction", np.nan)
    return r


def _bout_metrics(k: TrackKinematics, cfg: TrackConfig, r: dict, s: np.ndarray, e: np.ndarray,
                  t_valid: float, nev: int) -> None:
    """Bout-level metrics.  Bout i covers steps s[i]..e[i]-1, i.e. points s[i]..e[i]."""
    put = r.__setitem__
    for name in ("bout_displacement_mean", "bout_peak_speed_mean", "bout_disp_p90",
                 "bout_peak_speed_p90", "ibi_median", "ibi_cv", "ibi_burstiness",
                 "reorient_abs_mean", "reorient_bias", "bout_heading_R", "turn_frac",
                 "turn_chain_same", "laterality_abs", "halt_duration_median"):
        put(name, np.nan)
    nb = s.size
    if nb == 0:
        return
    valid = k.valid if k.valid is not None else np.isfinite(k.step)
    bdx, bdy = k.x[e] - k.x[s], k.y[e] - k.y[s]
    disp = np.hypot(bdx, bdy)
    peak = np.array([np.nanmax(k.speed[a:b]) for a, b in zip(s, e)])
    bh = np.degrees(np.arctan2(bdy, bdx))
    put("bout_displacement_mean", float(disp.mean()))
    put("bout_peak_speed_mean", float(peak.mean()))

    if nb >= 2:
        halts = np.array([k.t[s[i + 1]] - k.t[e[i]] for i in range(nb - 1)
                          if valid[e[i]:s[i + 1]].all()])
        if halts.size:
            put("halt_duration_median", float(np.median(halts)))
        ibi = np.array([k.t[s[i + 1]] - k.t[s[i]] for i in range(nb - 1)
                        if valid[s[i]:s[i + 1]].all()])
        if ibi.size >= max(nev, 2):
            put("ibi_median", float(np.median(ibi)))
            put("ibi_cv", float(ibi.std(ddof=1) / ibi.mean()) if ibi.mean() > 0 else np.nan)
            mu, sd = ibi.mean(), ibi.std()
            put("ibi_burstiness", float((sd - mu) / (sd + mu)) if (sd + mu) > 0 else np.nan)
        reor = (bh[1:] - bh[:-1] + 180.0) % 360.0 - 180.0
        if reor.size >= nev:
            put("reorient_abs_mean", float(np.mean(np.abs(reor))))
            pos, neg = np.sum(reor > 0), np.sum(reor < 0)
            put("reorient_bias", float((pos - neg) / (pos + neg)) if (pos + neg) else np.nan)
    if nb >= nev:
        put("bout_heading_R", circ_R(np.radians(bh)))
        put("bout_disp_p90", float(np.percentile(disp, 90)))
        put("bout_peak_speed_p90", float(np.percentile(peak, 90)))
        # turn features from bouts that clearly displace the animal: bouts of
        # about one threshold are mostly detection hopping back and forth
        big = disp >= cfg.real_bout_factor * k.step_threshold
        rb = bh[big]
        reor = (rb[1:] - rb[:-1] + 180.0) % 360.0 - 180.0
        if reor.size >= nev:
            turn = np.abs(reor) > cfg.turn_threshold_deg
            put("turn_frac", float(turn.mean()))
            sg = np.sign(reor)
            pair = turn[:-1] & turn[1:]
            if pair.sum() >= nev:
                put("turn_chain_same", float(np.mean(sg[:-1][pair] == sg[1:][pair])))
            if turn.sum() >= nev:
                put("laterality_abs",
                    float(abs((sg[turn] > 0).sum() - (sg[turn] < 0).sum()) / turn.sum()))


def _time_course(k: TrackKinematics, cfg: TrackConfig, r: dict, valid: np.ndarray,
                 moving: np.ndarray, dtv: np.ndarray, t_valid: float, span: tuple | None,
                 pauses: np.ndarray) -> None:
    put = r.__setitem__
    put("activity_late_early_log", np.nan); put("activity_bin_cv", np.nan)
    if pauses.size:
        put("longest_rest", float(pauses.max()))
        put("long_rest_frac", float(pauses[pauses >= cfg.long_rest_time].sum() / t_valid)
            if t_valid > 0 else np.nan)
    elif t_valid > 0:
        put("longest_rest", 0.0); put("long_rest_frac", 0.0)
    else:
        put("longest_rest", np.nan); put("long_rest_frac", np.nan)
    if t_valid <= 0 or k.n < 3:
        return
    t0, t1 = (span[0], span[1]) if span is not None else (k.t[0], k.t[-1])
    ts = k.t[:-1]                                  # each step's start time
    binw = float(cfg.activity_bin)
    if binw > 0:
        early = ts < 0.5 * (t0 + t1)
        te, tl = dtv[early].sum(), dtv[~early].sum()
        if te > binw and tl > binw:
            fe = dtv[early & moving].sum() / te
            fl = dtv[~early & moving].sum() / tl
            put("activity_late_early_log", float(np.log((fl + 0.005) / (fe + 0.005))))
        b = np.floor((ts - t0) / binw).astype(np.int64)
        b = np.clip(b, 0, None)
        nb = int(b.max()) + 1
        vt = np.bincount(b, weights=dtv, minlength=nb)
        dist = np.bincount(b, weights=np.where(moving, np.nan_to_num(k.step), 0.0), minlength=nb)
        ok = vt >= 0.5 * binw
        if ok.sum() >= 5:
            rate = dist[ok] / vt[ok]
            if rate.mean() > 0:
                put("activity_bin_cv", float(rate.std(ddof=1) / rate.mean()))


def _well_metrics(k: TrackKinematics, cfg: TrackConfig, r: dict, valid: np.ndarray,
                  moving: np.ndarray, t_valid: float, well: tuple | None, nev: int,
                  seed: int = 0, with_null: bool = True) -> None:
    put = r.__setitem__
    for name in ("edge_frac", "edge_frac_moving", "edge_frac_null", "edge_frac_excess",
                 "r_norm_mean", "centre_entry_rate", "well_coverage", "offwell_fraction"):
        put(name, np.nan)
    if well is None:
        return
    cx, cy, R = well[0], well[1], well[2]
    if not (np.isfinite(R) and R > 0):
        return
    edge_r = cleaning.edge_radius(cfg, R)
    rr = np.hypot(k.x - cx, k.y - cy) / R
    inwell = rr <= cleaning.OFFWELL_R
    put("offwell_fraction", float(1 - inwell.mean()))
    ri = rr[inwell]
    if ri.size:
        put("edge_frac", float(np.mean(ri > edge_r)))
        put("r_norm_mean", float(np.mean(ri)))
        if with_null and cfg.edge_null and cfg.edge_null > 0 and k.n > 1:
            rng = np.random.default_rng([int(cfg.edge_null_seed), int(seed)])
            rn = cleaning.bout_rotation_null((k.x - cx) / R, (k.y - cy) / R, moving,
                                             int(cfg.edge_null), cfg.edge_null_wall, rng)
            chance = float(np.mean(rn[inwell] > edge_r))
            put("edge_frac_null", chance)
            put("edge_frac_excess", r["edge_frac"] - chance)
    rm = 0.5 * (rr[:-1] + rr[1:])
    mv = moving & inwell[:-1] & inwell[1:]
    if mv.sum() >= nev:
        put("edge_frac_moving", float(np.mean(rm[mv] > edge_r)))
    inner = (rr < cleaning.CENTRE_R) & inwell
    enter = (~inner[:-1]) & inner[1:] & valid
    put("centre_entry_rate", float(enter.sum() / t_valid) if t_valid > 0 else np.nan)
    cell = cfg.coverage_cell if cfg.coverage_cell and cfg.coverage_cell > 0 else 2 * R / 16
    inside = rr <= 1.0
    ix = np.floor((k.x[inside] - cx) / cell).astype(np.int64)
    iy = np.floor((k.y[inside] - cy) / cell).astype(np.int64)
    cells = np.unique(np.stack([ix, iy], axis=1), axis=0) if ix.size else np.empty((0, 2))
    # the well's cells are those whose centre lies within R; a rim cell reached
    # from inside the well but centred outside it is not one of them
    visited = int((np.hypot((cells[:, 0] + 0.5) * cell, (cells[:, 1] + 0.5) * cell) <= R).sum())
    kk = int(np.ceil(R / cell)) + 1
    gi, gj = np.meshgrid(np.arange(-kk, kk), np.arange(-kk, kk))
    total = int((np.hypot((gi + 0.5) * cell, (gj + 0.5) * cell) <= R).sum())
    put("well_coverage", visited / total if total else np.nan)


def _rest_body(k: TrackKinematics, r: dict, valid: np.ndarray, moving: np.ndarray) -> None:
    """Medians of the detected object over frames that start a valid, still step."""
    e = k.extras
    rest = np.zeros(k.n, bool)
    rest[:-1] = valid & ~moving
    names = ("rest_major", "rest_minor", "rest_area", "rest_aspect", "rest_intensity",
             "rest_intensity_sd")
    for name in names:
        r[name] = np.nan
    if rest.sum() < 25:
        return

    def med(v):
        v = v[rest]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else np.nan

    for col, name in (("major", "rest_major"), ("minor", "rest_minor"), ("area", "rest_area"),
                      ("intensity_mean", "rest_intensity"), ("intensity_std", "rest_intensity_sd")):
        if col in e:
            r[name] = med(e[col])
    if "major" in e and "minor" in e:
        with np.errstate(divide="ignore", invalid="ignore"):
            r["rest_aspect"] = med(e["major"] / e["minor"])


def _msd_fit(k: TrackKinematics, max_frac: float) -> tuple[float, float, float]:
    """Time-averaged MSD, fitted as MSD(tau) = 4 D tau^alpha on log-log axes.

    Lags are counted in frames on the frame grid, so pairs that straddle a
    detection gap are compared at their true time separation.
    """
    if k.use_frame_grid and k.frames is not None:
        xs = _on_frame_grid(k.x, k.frames)
        ys = _on_frame_grid(k.y, k.frames)
    else:
        xs, ys = k.x, k.y
    n = xs.size
    if k.n < 12:
        return np.nan, np.nan, np.nan
    max_lag = max(3, int(n * max_frac))
    lags = np.unique(np.round(np.logspace(0, np.log10(max_lag), 20)).astype(int))
    lags = lags[(lags >= 1) & (lags < n)]
    if lags.size < 4:
        return np.nan, np.nan, np.nan
    msd = np.empty(lags.size)
    for i, L in enumerate(lags):
        d2 = (xs[L:] - xs[:-L]) ** 2 + (ys[L:] - ys[:-L]) ** 2
        msd[i] = np.nanmean(d2) if np.isfinite(d2).sum() >= 3 else np.nan
    dtm = k.mean_dt
    if not np.isfinite(dtm) or dtm <= 0:
        return np.nan, np.nan, np.nan
    tau = lags * dtm
    ok = np.isfinite(msd) & (msd > 0)
    if ok.sum() < 4:
        return np.nan, np.nan, np.nan
    lx, ly = np.log(tau[ok]), np.log(msd[ok])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(slope), float(math.exp(intercept) / 4.0), float(r2)


def _lateral_amplitude(k: TrackKinematics) -> float:
    """RMS deviation of the path from a smoothed centre line."""
    if k.n < 9:
        return np.nan
    try:
        from scipy.ndimage import uniform_filter1d

        w = max(5, min(k.n // 3, 31)) | 1
        sx = uniform_filter1d(k.x, w, mode="nearest")
        sy = uniform_filter1d(k.y, w, mode="nearest")
        return float(np.sqrt(np.mean((k.x - sx) ** 2 + (k.y - sy) ** 2)))
    except Exception:
        return np.nan


def _body_length(k: TrackKinematics) -> float:
    for key in ("major", "diameter"):
        if key in k.extras:
            v = k.extras[key]
            v = v[np.isfinite(v)]
            if v.size:
                return float(np.median(v))
    return np.nan


def _morphology(k: TrackKinematics, r: dict[str, float], tf: float, nev: int = 1) -> None:
    e = k.extras

    def stat(key: str, avg: str, std: str, scale: float = 1.0) -> None:
        if key in e:
            m, s = trimmed_stats(e[key], tf)
            r[avg] = m * scale
            r[std] = s * scale
        else:
            r[avg] = np.nan
            r[std] = np.nan

    stat("area", "avg_Area", "std_Area")
    stat("major", "avg_Major", "std_Major")
    stat("minor", "avg_Minor", "std_Minor")
    stat("intensity_mean", "avg_Intnsty", "std_Intnsty")

    if "major" in e and "minor" in e:
        with np.errstate(divide="ignore", invalid="ignore"):
            ar = e["major"] / e["minor"]
        ar = ar[np.isfinite(ar)]
        r["aspect_ratio"] = float(np.median(ar)) if ar.size else np.nan
        r["aspect_ratio_cv"] = float(ar.std() / ar.mean()) if ar.size and ar.mean() > 0 else np.nan
    else:
        r["aspect_ratio"] = r["aspect_ratio_cv"] = np.nan

    if "angle" in e:
        # body orientation is an axial quantity (mod 180 deg): double it before
        # averaging on the circle, then halve -- the macro averaged it linearly.
        ang = np.radians(e["angle"])
        ang = ang[np.isfinite(ang)]
        if ang.size:
            r["avg_AngleP"] = math.degrees(circ_mean(2 * ang) / 2.0)
            r["std_AngleP"] = math.degrees(circ_sd(2 * ang) / 2.0)
        else:
            r["avg_AngleP"] = r["std_AngleP"] = np.nan

        # drift: travel direction vs body axis over steps that have a heading,
        # both as axes; the body axis over a step is the axial mean of its ends
        has_heading = np.isfinite(k.heading)
        if has_heading.sum() >= nev and e["angle"].size == k.n:
            dy = -k.dy if k.flip_y_angle else k.dy
            travel = np.degrees(np.arctan2(dy, k.dx))
            axis = cleaning.axial_mean2_deg(e["angle"][:-1], e["angle"][1:])
            d = cleaning.axial_diff_deg(travel[has_heading], axis[has_heading])
            d = d[np.isfinite(d)]
            r["avg_drift"] = float(d.mean()) if d.size else np.nan
            r["std_drift"] = float(d.std()) if d.size else np.nan
        else:
            r["avg_drift"] = r["std_drift"] = np.nan
    else:
        r["avg_AngleP"] = r["std_AngleP"] = r["avg_drift"] = r["std_drift"] = np.nan

    if "intensity_std" in e:
        v = e["intensity_std"]
        v = v[np.isfinite(v)]
        if v.size > 1 and (v.max() - v.min()) > 0:
            z = (v - v.min()) / (v.max() - v.min())
            r["avg_estZ"] = float(z.mean())
            r["std_estZ"] = float(z.std())
        else:
            r["avg_estZ"] = r["std_estZ"] = np.nan
    else:
        r["avg_estZ"] = r["std_estZ"] = np.nan


# ==========================================================================
# Public entry point
# ==========================================================================
# How each animal's well centre was found (cleaning.well_geometry): a label
# column of the feature table, not a metric.  "own extent": the animal covered
# the well, so its own path gives the centre; "lattice": the centre was taken
# from the plate layout of the other wells; "own midpoint": neither was
# possible, so the midpoint of a path that did not cover the well was used.
WELL_CENTRE_COLUMN = "well_centre_source"
WELL_CENTRE_SOURCES = ("own extent", "lattice", "own midpoint")


def _edge_zone_settings(cfg: TrackConfig, wells: dict) -> dict:
    """How the wall zone was drawn, for the processing record: its width and,
    over the wells (reachable radii) of the run, where its inner edge fell."""
    radii = sorted({float(w[2]) for w in wells.values() if np.isfinite(w[2]) and w[2] > 0})
    inner = [cleaning.edge_radius(cfg, R) for R in radii] or [cleaning.EDGE_R]
    return {"edge_width": float(cfg.edge_width or 0.0), "edge_width_unit": cfg.edge_width_unit,
            "edge_width_length": cleaning.edge_width_length(cfg),
            "body_length": float(cfg.body_length or 0.0), "length_unit": cfg.length_unit,
            "edge_inner_r_min": float(min(inner)), "edge_inner_r_max": float(max(inner)),
            "edge_radius_min": float(min(radii)) if radii else np.nan,
            "edge_radius_max": float(max(radii)) if radii else np.nan,
            "edge_null": int(cfg.edge_null or 0), "edge_null_wall": cfg.edge_null_wall,
            "edge_null_seed": int(cfg.edge_null_seed)}


def compute_features(
    spots: SpotDataset,
    cfg: TrackConfig,
    selected: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> FeatureDataset:
    """Turn a spot-level coordinate table into a sample-level feature table.

    The returned dataset carries ``track_settings``: the movement threshold
    and how it was chosen, the body-angle convention, and per-recording spans.
    """
    df = spots.frame
    wanted = set(selected) if selected else set(METRICS)
    if cfg.arena == "wells":
        cleaning.edge_width_length(cfg)          # a width in body lengths needs body_length
        if cfg.edge_null_wall not in ("slide", "reflect"):
            raise ValueError(f"edge_null_wall must be 'slide' or 'reflect', not {cfg.edge_null_wall!r}.")

    groups = list(df.groupby("uid", observed=True, sort=False))
    total = len(groups)
    tracks: list[cleaning.CleanTrack] = []
    n_short = 0
    # the edge margin needs the image size; without it nothing is removed
    edge_active = bool(cfg.drop_edge_margin > 0 and cfg.image_width and cfg.image_height)
    n_edge = 0
    for uid, sub in groups:
        if len(sub) < cfg.min_spots:
            n_short += 1
            continue
        if edge_active:
            m = cfg.drop_edge_margin
            keep = ((sub["x"] >= m) & (sub["x"] <= cfg.image_width - m)
                    & (sub["y"] >= m) & (sub["y"] <= cfg.image_height - m))
            n_edge += int((~keep).sum())
            sub = sub.loc[keep]
            if len(sub) < cfg.min_spots:
                n_short += 1
                continue
        tracks.append(cleaning.clean_track(sub, cfg, uid))

    if not tracks:
        raise ValueError(
            f"No track survived filtering (min_spots={cfg.min_spots}). "
            "Lower the minimum track length or check the column mapping."
        )

    rec = cleaning.recording_settings(tracks, cfg)
    frame_dt = rec.threshold_info["frame_interval"]

    rows: list[dict] = []
    n_low = 0
    # what the cleaning did, over the tracks that reach the table, for the
    # processing record (somtrack.provenance)
    n_det = n_spk = n_steps = n_gap = n_smooth = 0
    n_centre: dict[str, int] = {}
    for i, c in enumerate(tracks):
        span = rec.spans.get(c.source)
        if cfg.min_detected_fraction > 0 and span is not None:
            nf = span[3] - span[2] + 1
            if nf > 0 and c.n / nf < cfg.min_detected_fraction:
                n_low += 1
                continue
        n_det += int(c.n)
        n_spk += int(np.count_nonzero(c.spike)) if c.spike is not None else 0
        n_steps += int(c.valid.size)
        n_gap += int(c.valid.size - np.count_nonzero(c.valid))
        n_smooth += int(c.smoothed)
        k = kinematics_from_clean(c, cfg, rec.threshold, frame_dt, rec.flip_y)
        row = _compute_one(k, cfg, wanted, span=span, well=rec.wells.get(c.uid),
                           seed=zlib.crc32(str(c.uid).encode("utf-8")))
        row["sample"] = str(c.uid).split("|")[-1] or str(c.uid)
        row["uid"] = c.uid
        row["group"] = c.group
        row["replicate"] = c.replicate
        row["source"] = c.source if "source" in df.columns else ""
        if c.uid in rec.wells:
            src = rec.wells[c.uid][3]
            row[WELL_CENTRE_COLUMN] = src
            n_centre[src] = n_centre.get(src, 0) + 1
        rows.append(row)

        if progress and (i % 25 == 0 or i == len(tracks) - 1):
            progress(i + 1, len(tracks))

    if not rows:
        raise ValueError(
            f"No track survived filtering (min_detected_fraction={cfg.min_detected_fraction})."
        )

    out = pd.DataFrame(rows)
    feature_names = [n for n in METRICS if n in out.columns and (not selected or n in wanted)]
    # a metric whose inputs were entirely missing is all-NaN: drop it silently
    feature_names = [n for n in feature_names if out[n].notna().any()]

    settings = rec.summary()
    settings["tracks_in"] = total
    settings["tracks_out"] = len(rows)
    settings["dropped_low_detection"] = n_low
    settings["dropped_short"] = n_short
    settings.update(
        despike=bool(cfg.despike), n_detections=n_det, n_spikes=n_spk,
        max_step_frames=int(cfg.max_step_frames), n_steps=n_steps, n_gap_steps=n_gap,
        smoothing_window=int(cfg.smoothing_window),
        smoothing_window_used=cleaning.smoothing_window(cfg), n_smoothed_tracks=n_smooth,
        use_trimmed_stats=bool(cfg.use_trimmed_stats), trim_fraction=float(cfg.trim_fraction),
        drop_edge_margin=float(cfg.drop_edge_margin), edge_margin_active=edge_active,
        n_edge_removed=n_edge, min_spots=int(cfg.min_spots),
        min_detected_fraction=float(cfg.min_detected_fraction))
    if cfg.arena == "wells":
        for src in WELL_CENTRE_SOURCES:
            settings["well_centres_" + src.replace(" ", "_")] = n_centre.get(src, 0)
        settings.update(_edge_zone_settings(cfg, rec.wells))
    if "turn_table" in rec.threshold_info:
        settings["turn_table"] = rec.threshold_info["turn_table"]

    meta = ["sample", "uid", "group", "replicate", "source"]
    labels = [WELL_CENTRE_COLUMN] if WELL_CENTRE_COLUMN in out.columns else []
    return FeatureDataset(
        frame=out[meta + labels + feature_names],
        feature_names=feature_names,
        id_column="sample",
        group_column="group",
        replicate_column="replicate",
        units={n: METRICS[n].formatted_unit(cfg.length_unit, cfg.time_unit) for n in feature_names},
        descriptions={n: METRICS[n].description for n in feature_names},
        track_settings=settings,
    )


__all__ = [
    "METRICS",
    "MetricSpec",
    "metrics_by_category",
    "available_metrics",
    "compute_features",
    "WELL_CENTRE_COLUMN",
    "WELL_CENTRE_SOURCES",
    "build_kinematics",
    "kinematics_from_clean",
    "TrackKinematics",
    "trimmed_stats",
    "auto_halt_threshold",
]
