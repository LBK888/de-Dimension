"""3.3: optional transforms, the processing record, and the fixes that came with them.

The record exists so a reader can tell processed data from raw data.  These
tests pin that every step which changes a value says so, with a count; that a
step switched off is listed as not applied; and that the transforms do what the
record claims.
"""

from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from somtrack.config import PreprocessConfig, SomConfig, TrackConfig
from somtrack.io_tables import FeatureDataset
from somtrack.metrics import WELL_CENTRE_COLUMN, compute_features, rayleigh_p
from somtrack.preprocess import LEGACY_UNSAFE, prepare
from somtrack.provenance import ProcessingRecord, build_record, coordinate_steps


def _table(seed=0, per_group=12, clutches=3, groups=("a", "b")):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(clutches):
        shift = rng.normal(0, 3, 4)
        for gi, g in enumerate(groups):
            for _ in range(per_group):
                v = rng.normal(0, 1, 4) + shift
                v[0] += gi
                rows.append({"group": g, "replicate": f"c{c}", "clutch": f"c{c}",
                             "m0": v[0], "m1": v[1], "m2": v[2],
                             "count": float(rng.lognormal(1.0, 1.0)), "m3": v[3]})
    frame = pd.DataFrame(rows)
    frame.insert(0, "sample", [f"s{i}" for i in range(len(frame))])
    names = ["m0", "m1", "m2", "count", "m3"]
    return FeatureDataset(frame=frame, feature_names=names)


def _quiet():
    warnings.filterwarnings("ignore")


# ==========================================================================
# Optional transforms
# ==========================================================================
def test_everything_optional_is_off_by_default():
    cfg = PreprocessConfig()
    assert cfg.log_transform == "none"
    assert cfg.centre_within == ""
    assert cfg.exclude_legacy_unsafe is False
    prep = prepare(_table(), cfg)
    keys = {s.key for s in prep.record if s.applied}
    assert not keys & {"log_transform", "centre_within", "legacy_unsafe"}
    assert prep.log_offsets == {}


def test_log_transform_acts_on_skewed_metrics_and_is_undone_for_display():
    ds = _table()
    prep = prepare(ds, PreprocessConfig(log_transform="auto", collinearity_threshold=1.0))
    assert set(prep.log_offsets) == {"count"}, "only the log-normal metric is skewed"
    step = next(s for s in prep.record if s.key == "log_transform")
    assert step.applied and "count" in str(step.detail)

    back = prep.inverse(prep.X)
    j = prep.feature_names.index("count")
    assert np.allclose(back[:, j], ds.frame["count"].to_numpy(), rtol=1e-9)
    k = prep.feature_names.index("m1")
    assert np.allclose(back[:, k], ds.frame["m1"].to_numpy(), rtol=1e-9)


def test_log_transform_skips_metrics_that_can_be_negative():
    ds = _table()
    ds.frame["neg"] = ds.frame["count"] - ds.frame["count"].median()
    ds.feature_names.append("neg")
    prep = prepare(ds, PreprocessConfig(log_transform="auto", collinearity_threshold=1.0))
    assert "neg" not in prep.log_offsets


def test_centring_within_clutch_lines_the_batches_up():
    ds = _table()
    raw = ds.frame.groupby("clutch")["m1"].mean()
    assert raw.max() - raw.min() > 1.0, "the fixture must have a clutch effect"

    prep = prepare(ds, PreprocessConfig(centre_within="clutch", scaler="none",
                                        collinearity_threshold=1.0))
    m1 = pd.Series(prep.X[:, prep.feature_names.index("m1")]).groupby(
        ds.frame["clutch"].to_numpy()).mean()
    assert m1.max() - m1.min() < 1e-9
    assert any(s.key == "centre_within" and s.applied for s in prep.record)


def test_centring_by_the_replicate_column_and_a_missing_column():
    ds = _table()
    prep = prepare(ds, PreprocessConfig(centre_within="replicate"))
    assert any(s.key == "centre_within" for s in prep.record)
    with pytest.raises(ValueError, match="not found"):
        prepare(ds, PreprocessConfig(centre_within="no_such_column"))


def test_centring_warns_where_a_level_holds_one_group():
    ds = _table()
    ds.frame.loc[ds.frame["group"] == "b", "clutch"] = "only_b"
    prep = prepare(ds, PreprocessConfig(centre_within="clutch"))
    assert any("removes that group's difference" in str(n) for n in prep.notes)


def test_legacy_columns_are_dropped_only_from_loaded_tables():
    ds = _table()
    ds.frame["avg_AngleT"] = np.random.default_rng(1).normal(size=len(ds.frame))
    ds.feature_names.append("avg_AngleT")
    prep = prepare(ds, PreprocessConfig(exclude_legacy_unsafe=True))
    assert "avg_AngleT" in prep.dropped_features
    step = next(s for s in prep.record if s.key == "legacy_unsafe")
    assert step.applied and LEGACY_UNSAFE["avg_AngleT"] in str(step.detail)

    ds.track_settings = {"method": "turn coherence"}       # computed here
    prep = prepare(ds, PreprocessConfig(exclude_legacy_unsafe=True))
    assert "avg_AngleT" in prep.feature_names
    assert not next(s for s in prep.record if s.key == "legacy_unsafe").applied


# ==========================================================================
# The record
# ==========================================================================
def _spots(spike_every=0):
    rng = np.random.default_rng(3)
    rows = []
    for j in range(8):
        n = 200
        x = np.cumsum(np.where(rng.random(n) < 0.2, 3.0, 0.0)) + rng.normal(0, 0.1, n)
        y = rng.normal(0, 0.1, n)
        if spike_every:
            x[5::spike_every] += 25.0                     # leave and come straight back
        frames = np.arange(n, dtype=float)
        keep = np.ones(n, bool)
        keep[50:53] = False                               # one detection gap per track
        rows.append(pd.DataFrame({"uid": f"g|1|s|{j}", "x": x[keep], "y": y[keep],
                                  "t": frames[keep], "group": "g", "replicate": 1,
                                  "source": "s"}))
    short = pd.DataFrame({"uid": "g|1|s|short", "x": np.arange(5.0), "y": np.zeros(5),
                          "t": np.arange(5.0), "group": "g", "replicate": 1, "source": "s"})
    return SimpleNamespace(frame=pd.concat(rows + [short], ignore_index=True))


def test_coordinate_cleaning_is_counted():
    _quiet()
    ds = compute_features(_spots(spike_every=40), TrackConfig(pixel_size=1.0,
                                                               frame_interval=1.0))
    s = ds.track_settings
    assert s["n_spikes"] >= 8 * 4
    assert s["n_gap_steps"] == 8
    assert s["dropped_short"] == 1 and s["tracks_out"] == 8
    steps = {st.key: st for st in coordinate_steps(s)}
    assert steps["despike"].applied and str(s["n_spikes"]) in str(steps["despike"].detail)
    assert steps["gaps"].applied
    assert steps["track_filter"].applied


def test_switched_off_cleaning_is_listed_as_not_applied():
    _quiet()
    ds = compute_features(_spots(), TrackConfig(pixel_size=1.0, frame_interval=1.0,
                                                despike=False, max_step_frames=0))
    steps = {st.key: st for st in coordinate_steps(ds.track_settings)}
    assert not steps["despike"].applied and "Switched off" in str(steps["despike"].detail)
    assert not steps["gaps"].applied


def _steps(cfg: TrackConfig, spots=None) -> dict:
    ds = compute_features(spots if spots is not None else _spots(), cfg)
    return {st.key: st for st in coordinate_steps(ds.track_settings)}


def test_smoothing_is_recorded_as_it_ran():
    _quiet()
    base = dict(pixel_size=1.0, frame_interval=1.0)
    s = _steps(TrackConfig(smoothing_window=3, **base))["smoothing"]
    assert not s.applied and "at least 5 frames" in str(s.detail)
    s = _steps(TrackConfig(smoothing_window=6, **base))["smoothing"]     # made odd
    assert s.applied and "over 7 frames" in str(s.detail)
    # the 5-detection track is kept but is not longer than the window
    s = _steps(TrackConfig(smoothing_window=7, min_spots=3, **base))["smoothing"]
    assert s.applied and "8 of 9 tracks" in str(s.detail)
    s = _steps(TrackConfig(smoothing_window=399, **base))["smoothing"]
    assert not s.applied and "none was smoothed" in str(s.detail)
    assert "smoothing" not in _steps(TrackConfig(**base))


def test_edge_trimming_is_recorded_as_it_ran():
    _quiet()
    base = dict(pixel_size=1.0, frame_interval=1.0)
    sp = _spots()
    sp.frame["x"] += 10.0                 # x from about 10 to 130, y about 50
    sp.frame["y"] += 50.0
    e = _steps(TrackConfig(drop_edge_margin=12.0, **base), sp)["edge"]
    assert not e.applied and "were not given" in str(e.detail)
    size = dict(image_width=200.0, image_height=100.0)
    ds = compute_features(sp, TrackConfig(drop_edge_margin=12.0, **size, **base))
    n = ds.track_settings["n_edge_removed"]
    assert n > 0
    e = {st.key: st for st in coordinate_steps(ds.track_settings)}["edge"]
    assert e.applied and str(n) in str(e.detail)
    e = _steps(TrackConfig(drop_edge_margin=1.0, **size, **base), sp)["edge"]
    assert not e.applied and "no detection lay within" in str(e.detail)


def _plate(resting: bool = True, stray: bool = False) -> SimpleNamespace:
    """Six wells of diameter 20 on a 25-unit pitch.  With ``resting`` the first
    larva stays at one wall, so its own path does not give its centre; with
    ``stray`` a seventh track sits between wells, too far from every lattice
    centre for the plate layout to place it."""
    rng = np.random.default_rng(4)
    paths = []
    for j, (cx, cy) in enumerate((cx, cy) for cx in (20.0, 45.0, 70.0)
                                 for cy in (20.0, 45.0)):
        if j == 0 and resting:
            r, th = rng.uniform(8, 10, 400), rng.uniform(-0.3, 0.3, 400)
        else:
            r, th = 10 * np.sqrt(rng.uniform(0, 1, 400)), rng.uniform(0, 2 * np.pi, 400)
        paths.append((cx + r * np.cos(th), cy + r * np.sin(th)))
    if stray:
        paths.append((32.5 + rng.uniform(-1, 1, 400), 32.5 + rng.uniform(-1, 1, 400)))
    return SimpleNamespace(frame=pd.concat([
        pd.DataFrame({"uid": f"g|1|s|{j}", "x": x, "y": y, "t": np.arange(400.0),
                      "group": "g", "replicate": 1, "source": "s"})
        for j, (x, y) in enumerate(paths)], ignore_index=True))


def test_well_centres_reach_the_feature_table_and_the_record():
    _quiet()
    cfg = TrackConfig(pixel_size=1.0, frame_interval=1.0, despike=False,
                      arena="wells", well_diameter=20.0)

    ds = compute_features(_plate(resting=False), cfg)
    assert set(ds.frame[WELL_CENTRE_COLUMN]) == {"own extent"}
    st = {s.key: s for s in coordinate_steps(ds.track_settings)}["well_centre"]
    assert not st.applied and "Every one of the 6 animals" in str(st.detail)

    ds = compute_features(_plate(), cfg)
    assert WELL_CENTRE_COLUMN in ds.frame.columns
    assert WELL_CENTRE_COLUMN not in ds.feature_names
    src = ds.frame.set_index("uid")[WELL_CENTRE_COLUMN]
    assert src["g|1|s|0"] == "lattice" and (src == "own extent").sum() == 5
    assert ds.subset(np.ones(6, bool)).frame[WELL_CENTRE_COLUMN].tolist() == src.tolist()
    st = {s.key: s for s in coordinate_steps(ds.track_settings)}["well_centre"]
    assert st.applied and not st.optional
    assert "1 of 6 animals" in str(st.detail) and "remaining centres (5)" in str(st.detail)

    ds = compute_features(_plate(stray=True), cfg)
    src = ds.frame.set_index("uid")[WELL_CENTRE_COLUMN]
    assert src["g|1|s|6"] == "own midpoint" and src["g|1|s|0"] == "lattice"
    st = {s.key: s for s in coordinate_steps(ds.track_settings)}["well_centre"]
    assert st.applied and "1 of 7 animals" in str(st.detail)
    assert "'own midpoint'" in str(st.detail)
    assert "1 came from the plate layout and 5 from" in str(st.detail)
    assert "well_centre" in set(build_record(ds, SimpleNamespace(record=[])).table()["key"])


def test_without_wells_there_is_no_well_centre():
    _quiet()
    ds = compute_features(_spots(), TrackConfig(pixel_size=1.0, frame_interval=1.0))
    assert WELL_CENTRE_COLUMN not in ds.frame.columns
    assert "well_centre" not in {s.key for s in coordinate_steps(ds.track_settings)}


def test_a_loaded_table_says_its_cleaning_is_unknown():
    steps = coordinate_steps({})
    assert len(steps) == 1 and steps[0].key == "loaded_table" and not steps[0].applied


def test_record_headline_and_table():
    prep = prepare(_table(), PreprocessConfig(log_transform="auto"))
    rec = build_record(_table(), prep)
    assert rec.processed
    assert "processed before the analysis" in str(rec.headline())
    t = rec.table()
    assert list(t.columns) == ["stage", "step", "applied", "what_was_done", "optional", "key"]
    assert {"log_transform", "scaling", "loaded_table"} <= set(t["key"])
    assert not ProcessingRecord().processed


def test_record_reaches_the_report_and_the_tables(tmp_path, monkeypatch):
    _quiet()
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from somtrack import pipeline
    from somtrack import som as som_mod
    from somtrack.config import AnalysisConfig
    from somtrack.report import build_report, render_markdown

    # 72 samples, scored on a subsample of 40 so the report has to say so
    monkeypatch.setattr(som_mod, "NEIGHBOURHOOD_MAX_SAMPLES", 40)

    cfg = AnalysisConfig()
    cfg.preprocess.log_transform = "auto"
    cfg.preprocess.centre_within = "clutch"
    cfg.export.out_dir = tmp_path
    cfg.embedding.methods = ["pca"]
    cfg.stats.n_permutations = 49
    cfg.stats.classification_permutations = 19
    cfg.stats.bootstrap = 50
    cfg.stats.importance_repeats = 2
    result = pipeline.run_analysis(_table(), cfg)
    assert result.processing.processed
    table = result.tables()["processing_record"]
    assert {"log_transform", "centre_within"} <= set(table.loc[table["applied"] == "yes",
                                                                "key"])
    md = render_markdown(build_report(result))
    assert "How the input data were processed" in md
    assert "Centring within batches" in md
    assert "trustworthiness" in result.quality and "continuity" in result.quality
    assert result.quality["neighbourhood_samples"] == 40
    assert "random subsample of 40 of the 72 samples" in md


# ==========================================================================
# Fixes
# ==========================================================================
def test_rayleigh_uses_the_resultant_length():
    rng = np.random.default_rng(0)
    n = 100
    a = rng.vonmises(0.0, 1.0, n)
    R = abs(np.mean(np.exp(1j * a)))
    Rn = n * R
    expected = math.exp(math.sqrt(1 + 4 * n + 4 * (n * n - Rn * Rn)) - (1 + 2 * n))
    assert rayleigh_p(a) == pytest.approx(min(1.0, expected))
    # Zar's worked example size: n = 100 and R = 0.30 give p of about 1e-4
    # (3.2 put n R^2 in place of n R and returned 0.44)
    b = np.r_[np.zeros(30), np.linspace(0, 2 * np.pi, 70, endpoint=False)]
    assert abs(np.mean(np.exp(1j * b))) == pytest.approx(0.30)
    assert 5e-5 < rayleigh_p(b) < 2e-4
    assert rayleigh_p(rng.uniform(-np.pi, np.pi, 500)) > 0.01


def test_effective_permutations_count_distinct_assignments():
    from somtrack.stats import analyse_blocks
    from somtrack.stats.blocks import effective_permutations, p_floor

    y = np.array([0, 0, 1, 1])
    assert effective_permutations(y, analyse_blocks(y, None)) == 3     # 4!/(2!2!) / 2 swaps
    y = np.array([0, 0, 1, 1, 1])
    assert effective_permutations(y, analyse_blocks(y, None)) == 10    # unequal sizes: no swap

    y = np.repeat([0, 1], 6)                                            # 2 dishes per group
    reps = np.repeat(np.arange(4), 3)
    st = analyse_blocks(y, reps)
    assert st.design == "nested"
    assert effective_permutations(y, st) == 3                           # 4!/(2!2!) / 2
    assert p_floor(3, 999) == pytest.approx(1 / 3)
    assert p_floor(10 ** 9, 999) == pytest.approx(1 / 1000)


def test_a_design_that_cannot_reach_significance_says_so():
    from somtrack.stats import analyse_blocks, analyse_separation, build_verdict

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 6)
    reps = np.repeat(np.arange(4), 3)
    X = rng.normal(size=(12, 5))
    st = analyse_blocks(y, reps)
    sep = analyse_separation(X, y, ["a", "b"], st, n_permutations=199, random_state=0)
    assert sep.p_resolution > 0.05
    assert "cannot show whether the groups differ" in str(sep.interpretation)
    v = build_verdict(separation=sep, structure=st, group_values=["a", "b"])
    assert v.confidence == "unknown"


def test_map_size_factor():
    assert SomConfig().resolved_size(100) == SomConfig(nodes_per_sqrt_n=5).resolved_size(100)
    w5, h5 = SomConfig(nodes_per_sqrt_n=5).resolved_size(200)
    w20, h20 = SomConfig(nodes_per_sqrt_n=20).resolved_size(200)
    assert w20 * h20 > 3 * w5 * h5
    assert SomConfig(width=7, height=5, nodes_per_sqrt_n=20).resolved_size(200) == (7, 5)


def test_growing_som_size_follows_the_spread_factor():
    from somtrack.gsom import train_gsom

    rng = np.random.default_rng(0)
    X = rng.normal(size=(180, 10))
    sizes = [train_gsom(X, SomConfig(algorithm="growing", spread_factor=sf, epochs=60,
                                     random_state=0)).n_nodes
             for sf in (0.05, 0.5, 0.95)]
    cap = round(10 * math.sqrt(180))
    assert sizes[0] < sizes[1] < sizes[2], sizes
    assert sizes[1] < cap, "a middle spread factor must not run to the cap"


def test_som_scan_is_scored_by_trustworthiness_not_quantisation_error():
    from somtrack.analysis.scan import scan_som

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    res = scan_som(X, SomConfig(epochs=30), {"nodes_per_sqrt_n": [2.0, 5.0, 20.0]},
                   n_jobs=1)
    assert res.criterion == "trustworthiness"
    qe = res.rows.set_index("nodes_per_sqrt_n")["quantisation_error"]
    assert qe[20.0] < qe[2.0], "QE always favours the biggest map ..."
    assert res.best["nodes_per_sqrt_n"] in set(res.plateau["nodes_per_sqrt_n"])
    smallest_on_plateau = res.plateau.sort_values("nodes")["nodes_per_sqrt_n"].iloc[0]
    assert res.best["nodes_per_sqrt_n"] == smallest_on_plateau
    assert "subsample" not in str(res.note)


def test_neighbourhood_scores_use_a_fixed_subsample_of_large_data(monkeypatch):
    """sklearn's trustworthiness needs about 22 N^2 bytes, so above the cap it is
    estimated on a subsample that every map of a scan shares."""
    from sklearn.manifold import trustworthiness

    from somtrack import som as som_mod
    from somtrack.analysis.scan import scan_som

    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 5))
    res = som_mod.train_som(X, SomConfig(epochs=20, random_state=0))
    monkeypatch.setattr(som_mod, "NEIGHBOURHOOD_MAX_SAMPLES", 60)

    idx = som_mod.neighbourhood_sample(150)
    assert idx.size == 60 and np.array_equal(idx, som_mod.neighbourhood_sample(150))
    assert som_mod.neighbourhood_sample(60) is None
    P = som_mod.map_positions(res)
    tw, ct = som_mod.neighbourhood_preservation(res, X)
    assert tw == pytest.approx(trustworthiness(X[idx], P[idx], n_neighbors=10))
    assert ct == pytest.approx(trustworthiness(P[idx], X[idx], n_neighbors=10))
    q = som_mod.quality_report(res, X=X)
    assert q["neighbourhood_samples"] == 60 and np.isfinite(q["trustworthiness"])

    scan = scan_som(X, SomConfig(epochs=10), {"nodes_per_sqrt_n": [2.0, 5.0]}, n_jobs=1)
    assert scan.best and "subsample of 60 samples" in str(scan.note)


def test_command_line_takes_the_new_options():
    from somtrack import cli

    args = cli._build_parser().parse_args([
        "run", "x.csv", "--features-table", "--log-skewed", "--skew-threshold", "1.5",
        "--centre-within", "clutch", "--exclude-legacy-unsafe",
        "--map-size-factor", "20"])
    assert args.log_skewed and args.skew_threshold == 1.5
    assert args.centre_within == "clutch" and args.exclude_legacy_unsafe
    assert args.map_size_factor == 20.0
    scan = cli._build_parser().parse_args(["scan", "x.csv"])
    assert scan.map_size_factors == "5,10,20"
