"""Feature-matrix preparation: NaN policy, scaling, pruning, weighting.

Keeps enough state to map codebook vectors back into original units, which is
what makes the SOM component planes readable as real measurements rather than
as 0-1 abstractions.

3.3 adds three optional transforms, all off by default -- dropping v1.2 macro
columns that cannot be interpreted, a log transform of skewed metrics, and
centring within batches such as clutches -- and records every step that acts
in ``PreparedData.record`` (see :mod:`somtrack.provenance`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import PreprocessConfig
from .i18n import Text, join_list
from .io_tables import FeatureDataset
from .provenance import STAGE_MATRIX, ProcessingStep

# Columns of the ImageJ macro v1.2 sample table that cannot be read as
# behaviour.  The macro averaged circular angles on a linear scale (+179 and
# -179 deg average to 0), and some means are signed and close to zero by
# construction.  This program computes its own metrics of the same names
# correctly, so the list is applied only to tables it did not compute.
LEGACY_UNSAFE: dict[str, str] = {
    "avg_AngleT": "linear mean of a circular heading",
    "std_AngleT": "linear SD of a circular heading",
    "avg_AngleP": "linear mean of an axial body angle",
    "std_AngleP": "linear SD of an axial body angle",
    "avg_acce": "signed mean acceleration, close to zero by construction",
    "avg_angacc": "signed mean angular acceleration, close to zero by construction",
    "avg_drift": "linear mean of the body axis across its 180 deg ambiguity",
    "std_drift": "linear SD of the body axis across its 180 deg ambiguity",
}


@dataclass
class PreparedData:
    X: np.ndarray                       # (n_samples, n_features), scaled
    feature_names: list[str]
    groups: np.ndarray                  # original group labels, per sample
    group_codes: np.ndarray             # 0..n_groups-1
    group_values: list                  # index -> original label
    replicates: np.ndarray
    sample_ids: np.ndarray
    keep_mask: np.ndarray               # which rows of the source frame survived
    centre: np.ndarray                  # per-feature offset used by the scaler
    scale: np.ndarray                   # per-feature divisor used by the scaler
    weights: np.ndarray                 # per-feature weight applied after scaling
    scaler: str = "zscore"
    dropped_features: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source: FeatureDataset | None = None
    # feature -> c, for features stored as log10(x + c)
    log_offsets: dict[str, float] = field(default_factory=dict)
    # every step that acted on the matrix, in order (somtrack.provenance)
    record: list[ProcessingStep] = field(default_factory=list)

    # ------------------------------------------------------------------
    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_groups(self) -> int:
        return len(self.group_values)

    def inverse(self, Xs: np.ndarray) -> np.ndarray:
        """Scaled space -> original measurement units (log transforms undone)."""
        w = np.where(self.weights > 0, self.weights, 1.0)
        out = (Xs / w) * self.scale + self.centre
        if self.log_offsets:
            out = np.array(out, dtype=float, copy=True)
            for j, name in enumerate(self.feature_names):
                c = self.log_offsets.get(name)
                if c is not None:
                    out[..., j] = np.power(10.0, out[..., j]) - c
        return out

    def group_replicate_codes(self) -> tuple[np.ndarray, list[tuple]]:
        pairs = list(zip(self.groups.tolist(), self.replicates.tolist()))
        uniq: list[tuple] = []
        seen: dict[tuple, int] = {}
        codes = np.empty(len(pairs), dtype=int)
        for i, p in enumerate(pairs):
            if p not in seen:
                seen[p] = len(uniq)
                uniq.append(p)
            codes[i] = seen[p]
        return codes, uniq

    def onehot_groups(self) -> np.ndarray:
        Y = np.zeros((self.n_samples, self.n_groups), dtype=float)
        Y[np.arange(self.n_samples), self.group_codes] = 1.0
        return Y


# --------------------------------------------------------------------------
_SCALERS = ("minmax", "zscore", "robust", "rank", "none")


def prepare(
    ds: FeatureDataset,
    cfg: PreprocessConfig,
    selected: list[str] | None = None,
) -> PreparedData:
    names = list(selected) if selected else list(ds.feature_names)
    names = [n for n in names if n in ds.frame.columns]
    if not names:
        raise ValueError(Text("No features selected."))

    frame = ds.frame
    notes: list[str] = []
    dropped: list[str] = []
    record: list[ProcessingStep] = []
    keep_rows = np.ones(len(frame), dtype=bool)
    S = STAGE_MATRIX

    def step(key: str, name: str, detail: str, applied: bool = True,
             optional: bool = True, note: bool = True) -> None:
        record.append(ProcessingStep(key, S, name, detail, applied, optional))
        if note and applied:
            notes.append(detail)

    # ---- 0. v1.2 macro columns that cannot be interpreted --------------
    if getattr(cfg, "exclude_legacy_unsafe", False):
        if getattr(ds, "track_settings", None):
            step("legacy_unsafe", "v1.2 columns that cannot be interpreted",
                 Text("Not applied: the metrics were computed by this program, which "
                      "calculates angles and accelerations correctly."), applied=False)
        else:
            bad = [n for n in names if n in LEGACY_UNSAFE]
            if bad:
                dropped += bad
                names = [n for n in names if n not in LEGACY_UNSAFE]
                why = join_list([Text("{name} ({reason})", name=n,
                                      reason=Text(LEGACY_UNSAFE[n])) for n in bad])
                step("legacy_unsafe", "v1.2 columns that cannot be interpreted",
                     Text("Dropped {n} column(s) of the v1.2 macro table that cannot "
                          "be read as behaviour: {why}.", n=len(bad), why=why))
            else:
                step("legacy_unsafe", "v1.2 columns that cannot be interpreted",
                     Text("None of the selected columns is on the list."),
                     applied=False)
            if not names:
                raise ValueError(Text("No features selected."))

    # pandas may hand back a read-only view; every step below writes in place
    X = np.array(frame[names].to_numpy(dtype=float), dtype=float, copy=True)

    # ---- 1. metrics with no value at all ------------------------------
    col_nan = np.isnan(X).sum(axis=0)
    all_nan = col_nan == X.shape[0]
    if all_nan.any():
        dropped += [n for n, f in zip(names, all_nan) if f]
        names = [n for n, f in zip(names, all_nan) if not f]
        X = X[:, ~all_nan]
        step("all_nan", "Empty metrics",
             Text("Dropped {n} all-NaN feature(s).", n=int(all_nan.sum())),
             optional=False)

    # ---- 2. log transform of skewed metrics (optional) ----------------
    log_offsets: dict[str, float] = {}
    if getattr(cfg, "log_transform", "none") == "auto":
        from scipy.stats import skew

        thr = float(cfg.log_skew_threshold)
        for j, n in enumerate(names):
            v = X[:, j][np.isfinite(X[:, j])]
            if v.size < 5 or v.min() < 0 or np.ptp(v) <= 1e-12:
                continue
            with np.errstate(all="ignore"), _quiet_nanmean():
                sk = float(skew(v))
            if not np.isfinite(sk) or sk <= thr:
                continue
            pos = v[v > 0]
            c = float(pos.min()) / 2.0 if pos.size else 1.0
            X[:, j] = np.log10(X[:, j] + c)
            log_offsets[n] = c
        if log_offsets:
            step("log_transform", "Log transform",
                 Text("{n} metric(s) with skewness above {thr:g} were replaced by "
                      "log10(x + c), c being half the smallest positive value: "
                      "{names}. Component planes and codebook tables are shown back "
                      "in original units.", n=len(log_offsets), thr=thr,
                      names=", ".join(log_offsets)))
        else:
            step("log_transform", "Log transform",
                 Text("No metric was skewed above {thr:g}; nothing was transformed.",
                      thr=thr), applied=False)

    # ---- 3. centring within batches (optional) ------------------------
    col = getattr(cfg, "centre_within", "") or ""
    if col:
        blocks = _block_column(ds, col)
        X, info = _centre_within(X, blocks, ds.groups)
        detail = Text("Each metric was centred within each level of '{col}' ({k} "
                      "levels): the level's mean was subtracted and the overall mean "
                      "added back, so batches line up before the map is trained.",
                      col=col, k=info["levels"])
        step("centre_within", "Centring within batches", detail)
        if info["single_group"]:
            notes.append(Text(
                "In {n} level(s) of '{col}' every sample belongs to one group ({levels}). "
                "Centring there removes that group's difference from the others; "
                "compare groups only within levels that hold several groups.",
                n=len(info["single_group"]), col=col,
                levels=", ".join(map(str, info["single_group"][:6]))
                + (" ..." if len(info["single_group"]) > 6 else "")))
        if info["single_sample"]:
            notes.append(Text(
                "{n} level(s) of '{col}' hold a single sample, which centring sets to "
                "the overall mean.", n=len(info["single_sample"]), col=col))

    # ---- 4. NaN policy ------------------------------------------------
    if cfg.nan_policy == "drop_sample":
        keep_rows = ~np.isnan(X).any(axis=1)
        n_drop = int((~keep_rows).sum())
        if n_drop:
            step("nan", "Missing values",
                 Text("Dropped {n} sample(s) containing NaN.", n=n_drop))
        X = X[keep_rows]
    elif cfg.nan_policy == "drop_feature":
        bad = np.isnan(X).any(axis=0)
        if bad.any():
            dropped += [n for n, f in zip(names, bad) if f]
            names = [n for n, f in zip(names, bad) if not f]
            X = X[:, ~bad]
            step("nan", "Missing values",
                 Text("Dropped {n} feature(s) containing NaN.", n=int(bad.sum())))
    else:  # impute_median
        n_nan = int(np.isnan(X).sum())
        if n_nan:
            med = np.nanmedian(X, axis=0)
            idx = np.where(np.isnan(X))
            X[idx] = np.take(med, idx[1])
            step("nan", "Missing values",
                 Text("Median-imputed {n} missing value(s).", n=n_nan))

    if X.shape[0] < 3:
        raise ValueError(Text("Fewer than 3 samples remain after the NaN policy."))

    # ---- 5. winsorise -------------------------------------------------
    if cfg.winsorise_quantile > 0:
        q = cfg.winsorise_quantile
        lo = np.nanquantile(X, q, axis=0)
        hi = np.nanquantile(X, 1 - q, axis=0)
        n_clip = int(((X < lo) | (X > hi)).sum())
        X = np.clip(X, lo, hi)
        base = Text("Winsorised to the [{lo:.1%}, {hi:.1%}] range.", lo=q, hi=1 - q)
        notes.append(base)
        record.append(ProcessingStep(
            "winsorise", S, "Winsorising",
            Text("{base} {n} value(s) were clipped.", base=base, n=n_clip)))

    # ---- 6. constant features ----------------------------------------
    if cfg.drop_constant:
        spread = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
        const = spread <= 1e-12
        if const.any():
            dropped += [n for n, f in zip(names, const) if f]
            names = [n for n, f in zip(names, const) if not f]
            X = X[:, ~const]
            for n in list(log_offsets):
                if n not in names:
                    log_offsets.pop(n)
            step("constant", "Constant metrics",
                 Text("Dropped {n} constant feature(s).", n=int(const.sum())))

    # ---- 7. scaling ---------------------------------------------------
    centre, scale, X = _scale(X, cfg.scaler)
    if cfg.scaler != "none":
        record.append(ProcessingStep(
            "scaling", S, "Scaling", Text(_SCALER_TEXT.get(cfg.scaler, cfg.scaler))))

    # ---- 8. collinearity pruning -------------------------------------
    if 0 < cfg.collinearity_threshold < 1.0 and X.shape[1] > 2:
        keep_f = _prune_collinear(X, cfg.collinearity_threshold)
        if not keep_f.all():
            removed = [n for n, f in zip(names, keep_f) if not f]
            dropped += removed
            step("collinear", "Collinear metrics", Text(
                "Pruned {n} feature(s) with |r| > {r:.2f}: {names}",
                n=len(removed), r=cfg.collinearity_threshold,
                names=", ".join(removed[:6]) + (" ..." if len(removed) > 6 else "")))
            names = [n for n, f in zip(names, keep_f) if f]
            X = X[:, keep_f]
            centre, scale = centre[keep_f], scale[keep_f]
            for n in removed:
                log_offsets.pop(n, None)

    # ---- 9. per-feature weights --------------------------------------
    w = np.array([float(cfg.feature_weights.get(n, 1.0)) for n in names])
    if not np.allclose(w, 1.0):
        X = X * w
        step("weights", "Feature weights", Text("Applied user feature weights."))

    if X.shape[1] < 2:
        raise ValueError(Text("Fewer than 2 usable features remain."))

    groups = ds.groups[keep_rows]
    group_values = _ordered_unique(groups)
    lookup = {v: i for i, v in enumerate(group_values)}
    group_codes = np.array([lookup[g] for g in groups], dtype=int)

    return PreparedData(
        X=np.ascontiguousarray(X, dtype=np.float64),
        feature_names=names,
        groups=groups,
        group_codes=group_codes,
        group_values=group_values,
        replicates=ds.replicates[keep_rows],
        sample_ids=ds.sample_ids[keep_rows],
        keep_mask=keep_rows,
        centre=centre,
        scale=scale,
        weights=w,
        scaler=cfg.scaler,
        dropped_features=dropped,
        notes=notes,
        source=ds,
        log_offsets=log_offsets,
        record=record,
    )


_SCALER_TEXT = {
    "zscore": "Every metric was standardised to mean 0 and SD 1 (z-score).",
    "minmax": "Every metric was rescaled to the 0-1 range of its own minimum and maximum.",
    "robust": "Every metric was centred on its median and divided by its interquartile range.",
    "rank": "Every metric was replaced by its rank, rescaled to 0-1.",
}


def _block_column(ds: FeatureDataset, col: str) -> np.ndarray:
    """The batch label of every row: the replicate column or any other column."""
    if col in ("replicate", ds.replicate_column) and ds.replicate_column in ds.frame:
        return ds.frame[ds.replicate_column].to_numpy()
    if col in ds.frame.columns:
        return ds.frame[col].to_numpy()
    raise ValueError(Text("Column '{col}' for centring was not found in the table.",
                          col=col))


def _centre_within(X: np.ndarray, blocks: np.ndarray, groups: np.ndarray
                   ) -> tuple[np.ndarray, dict]:
    """Subtract each block's mean and add the overall mean back (NaN-aware)."""
    X = np.array(X, dtype=float, copy=True)
    labels = pd.Series(blocks).astype(str).fillna("").to_numpy()
    with np.errstate(invalid="ignore"), _quiet_nanmean():
        grand = np.nanmean(X, axis=0)
        single_group, single_sample = [], []
        levels = pd.unique(labels)
        for b in levels:
            m = labels == b
            X[m] = X[m] - np.nanmean(X[m], axis=0) + grand
            if m.sum() == 1:
                single_sample.append(b)
            elif pd.unique(np.asarray(groups)[m]).size == 1:
                single_group.append(b)
    return X, {"levels": int(len(levels)), "single_group": single_group,
               "single_sample": single_sample}


class _quiet_nanmean:
    """An all-NaN column inside one block is fine: its values stay NaN."""

    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)
        return self

    def __exit__(self, *exc):
        return self._w.__exit__(*exc)


def _scale(X: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_f = X.shape[1]
    if name == "none":
        return np.zeros(n_f), np.ones(n_f), X
    if name == "minmax":
        lo = np.nanmin(X, axis=0)
        rng = np.nanmax(X, axis=0) - lo
        rng[rng <= 0] = 1.0
        return lo, rng, (X - lo) / rng
    if name == "robust":
        med = np.nanmedian(X, axis=0)
        q1, q3 = np.nanquantile(X, 0.25, axis=0), np.nanquantile(X, 0.75, axis=0)
        iqr = q3 - q1
        iqr[iqr <= 0] = 1.0
        return med, iqr, (X - med) / iqr
    if name == "rank":
        from scipy.stats import rankdata

        R = np.apply_along_axis(rankdata, 0, X)
        R = (R - 0.5) / R.shape[0]
        return np.zeros(n_f), np.ones(n_f), R
    # zscore
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd <= 0] = 1.0
    return mu, sd, (X - mu) / sd


def _prune_collinear(X: np.ndarray, thr: float) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C)
    n = C.shape[0]
    keep = np.ones(n, dtype=bool)
    # drop the later member of every over-correlated pair
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(i + 1, n):
            if keep[j] and abs(C[i, j]) > thr:
                keep[j] = False
    return keep


def _ordered_unique(a: np.ndarray) -> list:
    seen, out = set(), []
    for v in a.tolist():
        if v not in seen:
            seen.add(v)
            out.append(v)
    try:
        return sorted(out)
    except TypeError:
        return out


def feature_summary_table(prep: PreparedData) -> pd.DataFrame:
    """Per-feature descriptive statistics in original units, for the report."""
    src = prep.source
    rows = []
    for i, name in enumerate(prep.feature_names):
        col = src.frame.loc[prep.keep_mask, name].to_numpy(float) if src is not None else prep.X[:, i]
        rows.append({
            "feature": name,
            "unit": (src.units.get(name, "") if src else ""),
            "n": int(np.isfinite(col).sum()),
            "mean": float(np.nanmean(col)),
            "sd": float(np.nanstd(col)),
            "median": float(np.nanmedian(col)),
            "min": float(np.nanmin(col)),
            "max": float(np.nanmax(col)),
        })
    return pd.DataFrame(rows)


__all__ = ["PreparedData", "prepare", "feature_summary_table"]
