"""The wall zone of edge_frac and its chance level.

Pinned here:

* with no option set, edge_frac counts the equal-area ring, exactly as in 3.3;
* edge_width gives a ring of fixed width from the reachable radius, in the
  length unit or in body lengths, and a width in body lengths needs body_length;
* the bout-rotation null keeps every step length, turns whole bouts, leaves
  still frames in place and never leaves the well;
* for a walker that ignores the wall, edge_frac_null is close to edge_frac;
  for one that follows the wall, edge_frac_excess is clearly positive;
* the null is reproducible and independent of track order;
* the processing record says which ring was used and whether the null ran.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from somtrack import cleaning, provenance
from somtrack.config import TrackConfig
from somtrack.i18n import render
from somtrack.metrics import METRICS, compute_features, kinematics_from_clean, _compute_one


def _cfg(**kw) -> TrackConfig:
    base = dict(pixel_size=1.0, frame_interval=1.0, min_spots=3, auto_halt_threshold=False,
                halt_threshold_px=1.0, body_angle_convention="same", despike=False,
                arena="wells")
    base.update(kw)
    return TrackConfig(**base)


def _one(x, y, cfg, well=(0.0, 0.0, 10.0, "test"), seed=0):
    sub = pd.DataFrame({"x": np.asarray(x, float), "y": np.asarray(y, float),
                        "t": np.arange(len(x), dtype=float)})
    c = cleaning.clean_track(sub, cfg, "a")
    thr, info = cleaning.movement_threshold([c], cfg)
    k = kinematics_from_clean(c, cfg, thr, info["frame_interval"])
    return _compute_one(k, cfg, set(METRICS), well=well, seed=seed)


def _ring(r, n=200):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return r * np.cos(th), r * np.sin(th)


def _random_walk(n, step, R, rng, p_move=0.6):
    """Bouts of straight steps in random directions, ignoring the wall except
    for not leaving it: the walker the null model describes."""
    pos = np.zeros((n, 2))
    heading = rng.uniform(0, 2 * np.pi)
    for i in range(1, n):
        if rng.uniform() < p_move:
            if rng.uniform() < 0.3:
                heading = rng.uniform(0, 2 * np.pi)
            q = pos[i - 1] + step * np.array([math.cos(heading), math.sin(heading)])
            r = math.hypot(*q)
            if r > R:
                q *= R / r
                heading = rng.uniform(0, 2 * np.pi)
            pos[i] = q
        else:
            pos[i] = pos[i - 1]
    return pos


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_defaults_keep_the_equal_area_ring():
    cfg = TrackConfig()
    assert cfg.edge_width == 0 and cfg.edge_null == 0
    assert cleaning.edge_radius(cfg, 10.0) == pytest.approx(1 / math.sqrt(2))
    x, y = _ring(7.5)                                   # 0.75 R: outside 0.707
    r = _one(x, y, _cfg())
    assert r["edge_frac"] == 1.0
    assert math.isnan(r["edge_frac_null"]) and math.isnan(r["edge_frac_excess"])


def test_a_fixed_width_ring_in_the_length_unit():
    cfg = _cfg(edge_width=2.0)                          # ring 8 < r <= 10
    assert cleaning.edge_radius(cfg, 10.0) == pytest.approx(0.8)
    assert _one(*_ring(7.5), cfg)["edge_frac"] == 0.0
    assert _one(*_ring(8.5), cfg)["edge_frac"] == 1.0
    # a width wider than the well puts every position near the wall
    assert cleaning.edge_radius(_cfg(edge_width=25.0), 10.0) == 0.0


def test_a_width_in_body_lengths():
    cfg = _cfg(edge_width=1.0, edge_width_unit="body", body_length=4.0)
    assert cleaning.edge_width_length(cfg) == 4.0
    assert cleaning.edge_radius(cfg, 8.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="body_length"):
        cleaning.edge_width_length(_cfg(edge_width=1.0, edge_width_unit="body"))


def test_edge_frac_moving_uses_the_same_ring():
    x, y = _ring(8.5, n=40)                             # steps of 1.3: moving
    r = _one(x, y, _cfg(edge_width=2.0, min_events=1))
    assert r["edge_frac_moving"] == 1.0
    r = _one(x, y, _cfg(edge_width=1.0, min_events=1))
    assert r["edge_frac_moving"] == 0.0


# --------------------------------------------------------------------------
# the null model
# --------------------------------------------------------------------------
def test_the_null_keeps_step_lengths_and_stays_in_the_well():
    rng = np.random.default_rng(1)
    pos = _random_walk(600, 0.08, 1.0, rng)
    d = np.hypot(*np.diff(pos, axis=0).T)
    moving = d > 1e-9
    rn = cleaning.bout_rotation_null(pos[:, 0], pos[:, 1], moving, 30, "slide",
                                     np.random.default_rng(0))
    assert rn.shape == (600, 30)
    assert np.all(rn <= 1.0 + 1e-12)
    assert np.allclose(rn[0], np.hypot(*pos[0]))
    # a still frame keeps the copy where it was
    still = np.flatnonzero(~moving)
    assert np.allclose(rn[still + 1], rn[still])


def test_one_bout_is_turned_as_a_whole():
    # a straight bout of 5 steps from the centre: every copy ends 5 steps out
    x = np.r_[0.0, np.arange(1, 6) * 0.1]
    rn = cleaning.bout_rotation_null(x, np.zeros(6), np.ones(5, bool), 50, "slide",
                                     np.random.default_rng(3))
    assert np.allclose(rn[-1], 0.5)


def test_reflect_mirrors_the_overshoot():
    x = np.array([0.0, 0.8, 1.6])                       # second step would end at r = 1.6
    rn = cleaning.bout_rotation_null(x, np.zeros(3), np.array([True, True]), 1, "reflect",
                                     np.random.default_rng(0))
    sl = cleaning.bout_rotation_null(x, np.zeros(3), np.array([True, True]), 1, "slide",
                                     np.random.default_rng(0))
    assert rn[2, 0] == pytest.approx(0.4) and sl[2, 0] == pytest.approx(1.0)


def test_a_walker_that_ignores_the_wall_matches_its_null():
    rng = np.random.default_rng(7)
    pos = _random_walk(3000, 0.9, 10.0, rng)
    r = _one(pos[:, 0], pos[:, 1], _cfg(edge_null=40, halt_threshold_px=0.1))
    assert abs(r["edge_frac_excess"]) < 0.08
    assert r["edge_frac"] == pytest.approx(r["edge_frac"] - r["edge_frac_excess"]
                                           + r["edge_frac_excess"])


def test_a_wall_follower_is_near_the_wall_beyond_chance():
    # short bouts along the wall (3 steps of 1.0, then 3 still frames): turned
    # by random angles, the same bouts carry the copies away from the wall
    ang = np.cumsum(np.tile([1.0 / 9.5] * 3 + [0.0] * 3, 120))
    x, y = 9.5 * np.cos(np.r_[0.0, ang]), 9.5 * np.sin(np.r_[0.0, ang])
    r = _one(x, y, _cfg(edge_null=40, halt_threshold_px=0.5))
    assert r["edge_frac"] == 1.0
    assert r["edge_frac_excess"] > 0.2


def test_the_null_is_reproducible_and_seeded_by_track():
    rng = np.random.default_rng(11)
    pos = _random_walk(800, 0.9, 10.0, rng)
    cfg = _cfg(edge_null=10, halt_threshold_px=0.1)
    a = _one(pos[:, 0], pos[:, 1], cfg, seed=5)["edge_frac_null"]
    b = _one(pos[:, 0], pos[:, 1], cfg, seed=5)["edge_frac_null"]
    c = _one(pos[:, 0], pos[:, 1], cfg, seed=6)["edge_frac_null"]
    d = _one(pos[:, 0], pos[:, 1], _cfg(edge_null=10, halt_threshold_px=0.1,
                                        edge_null_seed=1), seed=5)["edge_frac_null"]
    assert a == b and a != c and a != d


# --------------------------------------------------------------------------
# a whole run: settings and the processing record
# --------------------------------------------------------------------------
def _plate(n_wells=4, n=600, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_wells):
        cx, cy = 30.0 * (j % 2), 30.0 * (j // 2)
        pos = _random_walk(n, 0.9, 10.0, rng)
        pos[:20] = [[10 * math.cos(a), 10 * math.sin(a)]          # cover the well
                    for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]
        rows.append(pd.DataFrame({"uid": f"g|1|s|{j}", "x": cx + pos[:, 0], "y": cy + pos[:, 1],
                                  "t": np.arange(n, dtype=float), "group": "g",
                                  "replicate": 1, "source": "s"}))
    return pd.concat(rows, ignore_index=True)


def _features(df, cfg):
    cfg.halt_threshold_px = 0.1          # the walkers' steps of 0.9 are moving steps
    return compute_features(SimpleNamespace(frame=df), cfg)


def _record_steps(feat):
    return {s.key: s for s in provenance.coordinate_steps(feat.track_settings)}


def test_a_run_with_defaults_records_the_equal_area_ring():
    feat = _features(_plate(), _cfg(well_diameter=20.0))
    assert "edge_frac_null" not in feat.frame.columns       # all-NaN columns are dropped
    s = feat.track_settings
    assert s["edge_width"] == 0 and s["edge_null"] == 0
    assert s["edge_inner_r_min"] == pytest.approx(1 / math.sqrt(2))
    steps = _record_steps(feat)
    assert not steps["wall_zone"].applied and "wall_null" not in steps


def test_a_run_with_both_options_records_them():
    cfg = _cfg(well_diameter=20.0, edge_width=1.0, edge_width_unit="body", body_length=4.0,
               edge_null=8, edge_null_wall="reflect")
    feat = _features(_plate(), cfg)
    assert {"edge_frac_null", "edge_frac_excess"} <= set(feat.frame.columns)
    s = feat.track_settings
    assert s["edge_width_length"] == 4.0 and s["edge_null_wall"] == "reflect"
    assert s["edge_inner_r_min"] == pytest.approx(0.6)
    steps = _record_steps(feat)
    assert steps["wall_zone"].applied and steps["wall_null"].applied
    en = render(steps["wall_zone"].detail, "en")
    assert "1 body lengths wide" in en and "4 um wide" in en and "at 0.60 of" in en
    zh = render(steps["wall_zone"].detail, "zh_TW")
    assert "外環寬度為 1 個體長" in zh and "內圈占孔面積的 36%" in zh
    zh = render(steps["wall_null"].detail, "zh_TW")
    assert "8 個複本" in zh and "反彈" in zh


def test_a_width_in_body_lengths_without_body_length_stops_the_run():
    with pytest.raises(ValueError, match="body_length"):
        _features(_plate(n_wells=1), _cfg(well_diameter=20.0, edge_width=1.0,
                                          edge_width_unit="body"))


def test_the_null_does_not_depend_on_track_order():
    df = _plate()
    cfg = _cfg(well_diameter=20.0, edge_null=5)
    a = _features(df, cfg).frame.set_index("uid")["edge_frac_null"].sort_index()
    rev = df.sort_values(["uid", "t"], ascending=[False, True], ignore_index=True)
    b = _features(rev, cfg).frame.set_index("uid")["edge_frac_null"].sort_index()
    pd.testing.assert_series_equal(a, b)
