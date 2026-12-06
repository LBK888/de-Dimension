"""Coordinate cleaning and the revised track metrics (3.2).

Pinned here:

* a single-frame jump-and-return is a detection error and is removed; real
  steps, and steps next to a detection gap, are left alone;
* no step is ever taken across a detection gap, and the track stays one track;
* a still animal has no heading, so turns come only from moving steps;
* the movement threshold found from turn coherence separates flicker from travel;
* the bout, time-course, well and resting-body metrics give the values worked
  out by hand on small tracks;
* every metric in the registry is written out in docs/METRICS.md.
"""

from __future__ import annotations

import math
import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from somtrack import cleaning
from somtrack.config import TrackConfig
from somtrack.metrics import METRICS, compute_features, kinematics_from_clean, _compute_one

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"


def _track(x, y, frames=None, **cols) -> pd.DataFrame:
    n = len(x)
    f = np.arange(n) if frames is None else np.asarray(frames)
    d = {"x": np.asarray(x, float), "y": np.asarray(y, float), "t": f.astype(float)}
    d.update({k: np.asarray(v, float) for k, v in cols.items()})
    return pd.DataFrame(d)


def _cfg(**kw) -> TrackConfig:
    base = dict(pixel_size=1.0, frame_interval=1.0, min_spots=3, auto_halt_threshold=False,
                halt_threshold_px=1.0, body_angle_convention="same")
    base.update(kw)
    return TrackConfig(**base)


def _metrics(sub: pd.DataFrame, cfg: TrackConfig, span=None, well=None) -> dict:
    c = cleaning.clean_track(sub, cfg, "a")
    thr, info = cleaning.movement_threshold([c], cfg)
    k = kinematics_from_clean(c, cfg, thr, info["frame_interval"])
    return _compute_one(k, cfg, set(METRICS), span=span, well=well)


# ==========================================================================
# Cleaning
# ==========================================================================
def test_a_single_frame_jump_and_return_is_removed():
    x = [0, 0, 5, 0, 0, 3, 6, 9]
    xs, ys, spike, jump = cleaning.despike(np.arange(8), x, np.zeros(8), min_dist=0.5)
    assert spike.tolist() == [False, False, True, False, False, False, False, False]
    assert xs[2] == 0 and jump[2] == 5
    assert np.array_equal(xs[5:], [3, 6, 9])            # real steps untouched


def test_an_alternating_detection_keeps_every_a_and_drops_every_b():
    x = [0, 2, 0, 2, 0, 2, 0]
    _, _, spike, _ = cleaning.despike(np.arange(7), x, np.zeros(7), min_dist=0.5)
    assert spike.tolist() == [False, True, False, True, False, True, False]


def test_frames_next_to_a_gap_are_never_called_spikes():
    # frame 2 is missing: 0,1,3 is not three consecutive frames
    xs, _, spike, _ = cleaning.despike([0, 1, 3, 4], [0, 5, 0, 0], np.zeros(4), min_dist=0.5)
    assert not spike.any()


def test_no_step_is_taken_across_a_detection_gap():
    sub = _track([0, 0, 0, 20, 20, 20], np.zeros(6), frames=[0, 1, 2, 10, 11, 12])
    c = cleaning.clean_track(sub, _cfg(), "a")
    assert c.valid.tolist() == [True, True, False, True, True]
    k = kinematics_from_clean(c, _cfg(), 1.0, 1.0)
    assert np.isnan(k.speed[2]) and not k.moving.any()
    assert c.x.size == 6                                 # positions on both sides are kept
    # the 20-pixel jump over the gap is not distance travelled
    r = _metrics(sub, _cfg())
    assert r["accum_distance"] == 0 and r["fraction_moving"] == 0
    assert r["gap_fraction"] == pytest.approx(1 / 5)


def test_the_legacy_settings_still_step_across_gaps():
    sub = _track([0, 0, 0, 20, 20, 20], np.zeros(6), frames=[0, 1, 2, 10, 11, 12])
    r = _metrics(sub, TrackConfig.legacy_defaults(pixel_size=1.0, frame_interval=1.0,
                                                   auto_halt_threshold=False))
    assert r["accum_distance"] == 20


def test_a_still_step_has_no_heading():
    # still, still, moving east, moving north: only one turn, of +90 deg
    sub = _track([0, 0, 0, 3, 3], [0, 0, 0, 0, 3])
    c = cleaning.clean_track(sub, _cfg(), "a")
    k = kinematics_from_clean(c, _cfg(), 1.0, 1.0)
    assert np.isnan(k.heading[:2]).all()
    assert np.isfinite(k.turn).sum() == 1
    assert math.degrees(k.turn[np.isfinite(k.turn)][0]) == pytest.approx(90)
    legacy = kinematics_from_clean(c, _cfg(angles_from_moving_only=False), 1.0, 1.0)
    assert legacy.heading[0] == 0.0                      # atan2(0, 0): the 3.1 behaviour


def test_turn_coherence_separates_flicker_from_travel():
    rng = np.random.default_rng(1)
    tracks = []
    for j in range(30):
        x, y = [0.0], [0.0]
        for i in range(600):
            if rng.random() < 0.1:                        # travel: 2-4 px, direction persists
                h = rng.normal(0, 0.3)
                step = rng.uniform(2, 4)
                x.append(x[-1] + step * math.cos(h)); y.append(y[-1] + step * math.sin(h))
            else:                                         # flicker between two pixels
                x.append(x[-1] + (0.6 if i % 2 else -0.6)); y.append(y[-1])
        sub = _track(x, y)
        tracks.append(cleaning.clean_track(sub, _cfg(despike=False), j))
    tab, thr = cleaning.turn_coherence_table(tracks, px_len=1.0)
    assert 0.75 <= thr <= 2.0, tab


def test_movement_threshold_precedence():
    c = cleaning.clean_track(_track([0, 1, 2, 3], [0, 0, 0, 0]), _cfg(), "a")
    thr, info = cleaning.movement_threshold([c], _cfg(halt_speed_threshold=7.0))
    assert thr == 7.0 and info["method"] == "explicit speed"
    thr, info = cleaning.movement_threshold([c], _cfg(halt_threshold_px=1.5, pixel_size=2.0,
                                                      frame_interval=0.5))
    assert thr == pytest.approx(1.5 * 2.0 / 0.5) and info["method"] == "fixed step"


def test_a_step_exactly_at_the_threshold_is_not_movement_in_any_unit():
    sub = _track([0, 1, 2, 3, 4], np.zeros(5))
    for px, dt in ((1.0, 1.0), (0.1, 0.08), (0.0254, 1 / 30)):
        r = _metrics(sub, _cfg(pixel_size=px, frame_interval=dt))
        assert r["fraction_moving"] == 0


# ==========================================================================
# Metrics worked out by hand
# ==========================================================================
def _bout_track():
    """Three 2-step bouts of 3 px east, separated by 3- and 5-frame halts."""
    x = [0.0]
    for seg in ("mm", "hhh", "mm", "hhhhh", "mm"):
        for c in seg:
            x.append(x[-1] + (3.0 if c == "m" else 0.0))
    return _track(x, np.zeros(len(x)))


def test_bout_metrics_by_hand():
    r = _metrics(_bout_track(), _cfg(min_events=1))
    # 14 steps of 1 s: 6 moving
    assert r["fraction_moving"] == pytest.approx(6 / 14)
    assert r["bout_rate"] == pytest.approx(3 / 14)
    assert r["distance_rate"] == pytest.approx(18 / 14)
    assert r["speed_moving_mean"] == pytest.approx(3.0)
    assert r["mean_run_duration"] == pytest.approx(2.0)
    assert r["halt_duration_median"] == pytest.approx(4.0)       # halts of 3 and 5 s
    assert r["ibi_median"] == pytest.approx(6.0)                 # starts at 0, 5, 12
    assert r["bout_displacement_mean"] == pytest.approx(6.0)
    assert r["reorient_abs_mean"] == pytest.approx(0.0)
    assert r["bout_heading_R"] == pytest.approx(1.0)
    assert r["longest_rest"] == pytest.approx(5.0)
    assert r["long_rest_frac"] == pytest.approx(5 / 14)          # long_rest_time = 5


def test_a_halt_broken_by_a_gap_is_not_a_halt():
    sub = _bout_track()
    frames = np.arange(len(sub))
    frames[4:] += 1                                            # a missed frame inside the first halt
    sub["t"] = frames.astype(float)
    r = _metrics(sub, _cfg(min_events=1))
    assert r["halt_duration_median"] == pytest.approx(5.0)       # only the second halt counts


def test_untrimmed_statistics_are_the_default():
    sub = _track(np.cumsum([0] + [0.2] * 40 + [3] * 5), np.zeros(46))
    r = _metrics(sub, _cfg())
    sp = np.r_[[0.2] * 40, [3] * 5]
    assert r["avg_velocity"] == pytest.approx(sp.mean())
    trimmed = _metrics(sub, _cfg(use_trimmed_stats=True))
    assert trimmed["avg_velocity"] == pytest.approx(0.2)        # the moving steps are cut away


def test_drift_uses_the_axial_mean_body_axis_and_the_angle_convention():
    # travelling along +x while the body axis reads -5 / +5 deg (y up) -> drift 0
    x = np.arange(0, 30, 3.0)
    ang = np.where(np.arange(10) % 2, 5.0, -5.0)
    sub = _track(x, np.zeros(10), angle=ang)
    r = _metrics(sub, _cfg(min_events=1))
    assert r["avg_drift"] == pytest.approx(0.0, abs=1e-9)
    # a body axis at +30 deg counted y-up is -30 deg in image coordinates
    sub = _track(np.arange(0, 30, 3.0) * math.cos(math.radians(-30)),
                 np.arange(0, 30, 3.0) * math.sin(math.radians(-30)), angle=np.full(10, 30.0))
    same = _metrics(sub, _cfg(min_events=1))["avg_drift"]
    c = cleaning.clean_track(sub, _cfg(min_events=1), "a")
    k = kinematics_from_clean(c, _cfg(min_events=1), 1.0, 1.0, flip_y_angle=True)
    flipped = _compute_one(k, _cfg(min_events=1), set(METRICS))["avg_drift"]
    assert same == pytest.approx(60.0) and flipped == pytest.approx(0.0, abs=1e-9)


def test_rest_body_metrics_use_still_frames_only():
    n = 60
    x = np.r_[np.zeros(40), np.arange(1, 21) * 3.0]
    major = np.r_[np.full(40, 10.0), np.full(20, 14.0)]
    sub = _track(x, np.zeros(n), major=major, minor=np.full(n, 2.0))
    r = _metrics(sub, _cfg())
    assert r["rest_major"] == 10.0 and r["rest_aspect"] == 5.0
    assert r["avg_Major"] == pytest.approx(major.mean())


def test_time_course_compares_the_two_halves_of_the_recording():
    # 400 frames of 1 s; moving every step in the second half only
    x = np.r_[np.zeros(201), np.arange(1, 200) * 3.0]
    r = _metrics(_track(x, np.zeros(400)), _cfg(), span=(0.0, 399.0, 0, 399))
    assert r["activity_late_early_log"] == pytest.approx(math.log((1 + 0.005) / 0.005), rel=1e-3)
    assert r["activity_bin_cv"] > 0


def test_well_metrics_on_a_circle():
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    sub = _track(50 + 9 * np.cos(th), 50 + 9 * np.sin(th))    # circling at r = 0.9 R
    r = _metrics(sub, _cfg(arena="wells"), well=(50.0, 50.0, 10.0, "test"))
    assert r["edge_frac"] == 1.0 and r["r_norm_mean"] == pytest.approx(0.9)
    assert r["centre_entry_rate"] == 0 and r["offwell_fraction"] == 0
    assert 0 < r["well_coverage"] < 0.5


def test_a_fully_explored_well_has_coverage_one():
    # a fine raster over the whole disc also reaches the rim cells whose centre
    # lies outside R; they are not cells of the well and must not be counted
    g = np.arange(-10.0, 10.0001, 0.2)
    gx, gy = np.meshgrid(g, g)
    keep = np.hypot(gx, gy) <= 10.0
    sub = _track(50 + gx[keep], 50 + gy[keep])
    r = _metrics(sub, _cfg(arena="wells", despike=False), well=(50.0, 50.0, 10.0, "test"))
    assert r["well_coverage"] == pytest.approx(1.0)


def test_well_geometry_recovers_a_plate_layout():
    rng = np.random.default_rng(0)
    centres = [(cx, cy) for cx in (20.0, 45.0, 70.0) for cy in (20.0, 45.0)]
    tracks = []
    for j, (cx, cy) in enumerate(centres):
        if j == 0:                                            # a larva that stays at one wall
            r, th = rng.uniform(8, 10, 400), rng.uniform(-0.3, 0.3, 400)
        else:
            r, th = 10 * np.sqrt(rng.uniform(0, 1, 400)), rng.uniform(0, 2 * np.pi, 400)
        sub = _track(cx + r * np.cos(th), cy + r * np.sin(th))
        tracks.append(cleaning.clean_track(sub, _cfg(despike=False), j))
    g = cleaning.well_geometry(tracks, diameter=20.0)
    assert g.loc[0, "well_centre_source"] == "lattice"
    assert np.allclose(g[["cx", "cy"]].to_numpy(), centres, atol=1.0)


def test_compute_features_reports_its_track_settings():
    rng = np.random.default_rng(2)
    rows = []
    for j in range(6):
        x = np.cumsum(np.where(rng.random(300) < 0.15, 3.0, 0.0)) + rng.normal(0, 0.1, 300)
        rows.append(pd.DataFrame({"uid": f"g|1|s|{j}", "x": x, "y": rng.normal(0, 0.1, 300),
                                  "t": np.arange(300.0), "group": "g", "replicate": 1, "source": "s"}))
    fr = pd.concat(rows, ignore_index=True)
    ds = compute_features(SimpleNamespace(frame=fr), TrackConfig(pixel_size=1.0, frame_interval=1.0))
    s = ds.track_settings
    assert s["method"] in ("turn coherence", "otsu (turn coherence found none)", "otsu")
    assert s["tracks_out"] == 6 and "speed" in s
    assert "fraction_moving" in ds.feature_names

    part = ds.subset(np.arange(len(ds.frame)) < 3)
    assert len(part.frame) == 3 and part.track_settings == s
    assert part.track_settings is not s


def test_min_detected_fraction_drops_sparse_tracks():
    full = _track(np.arange(100.0), np.zeros(100))
    sparse = _track(np.arange(30.0), np.zeros(30), frames=np.arange(30) * 3)
    fr = pd.concat([full.assign(uid="a"), sparse.assign(uid="b")], ignore_index=True)
    fr = fr.assign(group="g", replicate=1, source="s")
    ds = compute_features(SimpleNamespace(frame=fr), _cfg(min_detected_fraction=0.5))
    assert ds.frame["uid"].tolist() == ["a"] and ds.track_settings["dropped_low_detection"] == 1


# ==========================================================================
# Documentation
# ==========================================================================
@pytest.mark.parametrize("doc", ["METRICS.md", "METRICS_TW.md"])
def test_every_metric_is_written_out_in_the_docs(doc):
    text = (DOCS / doc).read_text(encoding="utf-8")
    documented = set(re.findall(r"^\|\s*`([A-Za-z_0-9]+)`", text, flags=re.M))
    missing = sorted(set(METRICS) - documented)
    assert not missing, f"{doc} lacks {missing}"
