#!/usr/bin/env python3
"""
Recreate the outer-fold test sets used by DeepViability_train.py and, optionally,
run the non-monotonic-response analysis on them.

The split mirrors the training script exactly: the same CSV, the same row order
and StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42) stratified
on `is_mono` and grouped on `group`.

Optionally, each test set can be separated by source dataset:
  - O'Neil rows have a BatchID value
  - ALMANAC rows have no BatchID (NaN)

Non-monotonic response analysis (--nonmonotonic)
------------------------------------------------
For every held-out combination matrix (one `group` of one dataset):
  1. Average replicate measurements per (conc_row, conc_col) cell, in raw
     (un-normalized) viability units.
  2. Take first differences of viability along each row (fixed conc_row,
     increasing conc_col) and each column (fixed conc_col, increasing conc_row).
     Missing cells are skipped, so differences are between consecutive measured
     concentrations.
  3. Flag the line if a rise greater than delta follows a fall (any earlier
     difference < -min_fall) in the same line, where
         delta = max(k * sigma, 0.10)   (k = --sigma_multiplier, default 3)
     and sigma is the pooled replicate SD of NCI-ALMANAC measurements
     (cells with >= 2 replicates; in this data these are monotherapy cells,
     since ALMANAC combination cells are measured once).
  4. A matrix (surface) is non-monotonic if any of its rows/columns is flagged.

It then reports how many surfaces are flagged, what fraction of the test set
they represent, and the pointwise error of the model on that subset against a
parametric comparator.

Default comparator (--hill_mode mono_edges): a Hill curve with top fixed at 1,
    v(x) = E + (1 - E) / (1 + 10^(h (x - logC))),
is fitted with scipy to each drug's monotherapy edge of the matrix, the two
curves are combined with Bliss independence, v(a, b) = v_A(a) * v_B(b) (default),
or Loewe additivity, a / A(y) + b / B(y) = 1 (--additivity loewe), and both
methods are scored on the combination (interior) cells only. The comparator
never sees the cells it is scored on.

What counts as the edge (--edge_scope). Monotherapy is stored as separate
is_mono groups per (drug, cell line), pooled over plates, so a matrix's edges
are recovered as follows:
  matrix (default): same dataset, drug, cell line and batch (O'Neil BatchID)
      as the matrix, and only the doses that appear in the matrix. ALMANAC
      monotherapy always contains the 3 matrix doses, so its edges are exactly
      those. O'Neil measured monotherapy on its own 8-point grid, which does
      not contain the 4 combination doses, so there the whole same-batch curve
      is used and the Hill fit interpolates to the matrix doses.
  pooled: one curve per (dataset, drug, cell line) over all monotherapy
      measurements (all batches and doses).

Alternative (--hill_mode in_sample, the earlier version): a Hill surface fitted
with scipy to all cells of the same matrix it is scored on:
    v(a, b) = T - S * (1 - g_A(a) * g_B(b)),   g(x) = 1 / (1 + 10^(h (x - logC)))
with a, b = log10 molar concentrations, T = top, S >= 0 = span, h >= 0, i.e. a
Bliss-style product of two Hill curves that is monotone non-increasing in both
doses. The Hill surface is fitted in-sample to each held-out matrix (no
training), while the model predictions are out-of-sample.

Model predictions are read from CSVs produced by predict_viabilities_multi_gpu
(Summarize_viability_logs.py): the test rows with a `predicted_viability`
column in normalized units. Rows are matched on `orig_index` if present,
otherwise by position (and checked for consistency).

Usage:
    python get_outer_test_sets.py --out_dir ./out/test_sets
    python get_outer_test_sets.py --out_dir ./out/test_sets --split_by_dataset
    python get_outer_test_sets.py --out_dir ./out/test_sets --folds 0 2
    python get_outer_test_sets.py --out_dir ./out/nonmono --skip_export --nonmonotonic \\
        --folds 0 --predictions ./data/oneil_almanac_ccle_filtered_predictions.csv
    python get_outer_test_sets.py --out_dir ./out/nonmono --skip_export --nonmonotonic \\
        --predictions "./preds/fold_{fold}_predictions.csv"

Can also be imported:
    from get_outer_test_sets import load_data, get_outer_test_sets
"""

import argparse
import os
import re
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import StratifiedGroupKFold

# Must match DeepViability_train.py
ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED = "./data/oneil_almanac_ccle_filtered_normalized_grouped.csv"
N_OUTER_SPLITS = 3
RANDOM_STATE = 42

# Normalization parameters written by Preprocess_Data.py
VIABILITY_PARAMS = "./data/oneil_almanac_params.txt"
CONC_PARAMS = "./data/oneil_almanac_conc_params.txt"


# --------------------------------------------------------------------------- #
# Test-set reconstruction
# --------------------------------------------------------------------------- #
def load_data(path=ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED):
    """Load the dataset the same way DeepViability_train.py does."""
    return pd.read_csv(
        path,
        delimiter=",",
        dtype={
            "drug_row": str,
            "conc_row": float,
            "drug_col": str,
            "conc_col": float,
            "cell_line_name": str,
            "is_mono": int,
            "viability": float,
        },
    )


def dataset_labels(df):
    """'oneil' for rows with a BatchID, 'almanac' for rows without."""
    return pd.Series(np.where(df["BatchID"].notna(), "oneil", "almanac"), index=df.index)


def split_by_dataset(df):
    """Split rows into O'Neil (has BatchID) and ALMANAC (no BatchID)."""
    has_batch = df["BatchID"].notna()
    return {"oneil": df[has_batch], "almanac": df[~has_batch]}


def get_outer_test_sets(df, separate_datasets=False):
    """
    Yield (outer_fold, test_df) for every outer fold, or
    (outer_fold, {"oneil": df, "almanac": df}) if separate_datasets is True.

    test_df keeps the original row index of `df`.
    """
    sgkf_outer = StratifiedGroupKFold(
        n_splits=N_OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    for outer_fold, (_, test_idx) in enumerate(
        sgkf_outer.split(df, y=df["is_mono"], groups=df["group"])
    ):
        test_df = df.iloc[test_idx]
        yield outer_fold, (split_by_dataset(test_df) if separate_datasets else test_df)


# --------------------------------------------------------------------------- #
# Normalization helpers
# --------------------------------------------------------------------------- #
def read_params(path):
    """Parse lines like 'viability mean: 0.81' into {'viability': {'mean': 0.81}}."""
    params = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"\s*(\S+)\s+(mean|std):\s*(\S+)", line)
            if m:
                params.setdefault(m.group(1), {})[m.group(2)] = float(m.group(3))
    return params


# Preprocess_Data.normalize_concentrations() takes log10(conc + CONC_PSEUDOCOUNT)
# before z-scoring, so undoing the z-score leaves the pseudocount inside the log.
CONC_PSEUDOCOUNT = 1e-12


def log_dose_to_molar(log_dose):
    """
    True molar concentration from the 'log_a'/'log_b' produced by denormalize().

    Use this whenever a dose is REPORTED in physical units: 10**log_dose alone
    overstates it by CONC_PSEUDOCOUNT, which is negligible at micromolar but
    is ~17% at 6 pM. Analysis code does not need it -- the criteria use doses
    only for ordering and for matching matrix doses to monotherapy doses, and
    both sides carry the same offset.
    """
    return np.power(10.0, log_dose) - CONC_PSEUDOCOUNT


def denormalize(df, viab_params, conc_params):
    """
    Add raw viability ('v') and log10 molar concentrations ('log_a', 'log_b').

    'log_a'/'log_b' are log10(conc + CONC_PSEUDOCOUNT); call log_dose_to_molar()
    to recover the true concentration for display.
    """
    out = df.copy()
    vp = viab_params["viability"]
    out["v"] = out["viability"] * vp["std"] + vp["mean"]
    out["log_a"] = out["conc_row"] * conc_params["conc_row"]["std"] + conc_params["conc_row"]["mean"]
    out["log_b"] = out["conc_col"] * conc_params["conc_col"]["std"] + conc_params["conc_col"]["mean"]
    if "predicted_viability" in out:
        out["pred_v"] = out["predicted_viability"] * vp["std"] + vp["mean"]
    return out


# --------------------------------------------------------------------------- #
# Replicate noise
# --------------------------------------------------------------------------- #
def almanac_replicate_sigma(df, viab_params):
    """
    Pooled replicate SD (raw viability units) over ALMANAC cells with >= 2
    replicates: sqrt(sum((n_i - 1) s_i^2) / sum(n_i - 1)).
    Also returns the median per-cell SD and the number of cells used.
    """
    vp = viab_params["viability"]
    alm = df[df["BatchID"].isna()]
    v = alm["viability"] * vp["std"] + vp["mean"]
    g = v.groupby([alm["group"], alm["conc_row"], alm["conc_col"]], dropna=False)
    n, var = g.size(), g.var(ddof=1)
    rep = n > 1
    if not rep.any():
        raise ValueError("No ALMANAC replicates found to estimate sigma.")
    pooled = float(np.sqrt(((n[rep] - 1) * var[rep]).sum() / (n[rep] - 1).sum()))
    median = float(np.sqrt(var[rep]).median())
    return pooled, median, int(rep.sum())


# --------------------------------------------------------------------------- #
# Non-monotonicity criterion
# --------------------------------------------------------------------------- #
def line_rebound(values, delta, min_fall=0.0):
    """
    For a 1D line of viabilities ordered by increasing concentration (NaN =
    unmeasured), return (flagged, largest rise that follows a fall).
    """
    v = values[~np.isnan(values)]
    if len(v) < 3:
        return False, 0.0
    d = np.diff(v)
    prior_fall = np.concatenate([[False], np.logical_or.accumulate(d[:-1] < -min_fall)])
    rises = d[prior_fall]
    max_rise = float(rises.max()) if len(rises) else 0.0
    return bool(np.any(d[prior_fall] > delta)), max_rise


def matrix_rebound(mat, delta, min_fall=0.0):
    """
    mat: 2D array, rows = increasing conc_row, cols = increasing conc_col.
    Returns (n_lines, n_flagged_lines, max_rebound).
    """
    lines = [mat[i, :] for i in range(mat.shape[0])] + [mat[:, j] for j in range(mat.shape[1])]
    n_lines, n_flagged, max_rise = 0, 0, 0.0
    for line in lines:
        if np.sum(~np.isnan(line)) < 3:
            continue
        n_lines += 1
        flagged, rise = line_rebound(line, delta, min_fall)
        n_flagged += flagged
        max_rise = max(max_rise, rise)
    return n_lines, n_flagged, max_rise


# --------------------------------------------------------------------------- #
# Plateau criterion
# --------------------------------------------------------------------------- #
# A plateau, unlike a rebound, lies INSIDE the Hill model class: the Hill form
# is "fall, then flatten at E", and Bliss/Loewe built from Hill edges reproduce
# plateaus by construction. The plateau that an additive surface cannot produce
# is one where the combination stops responding while a monotherapy edge is
# still falling: if either edge still drops, Bliss requires v_A(a) * v_B(b) to
# keep dropping, and Loewe likewise. Condition 4 below is what makes the test
# discriminating; without it the criterion mostly selects ordinary saturation.
#
# All four conditions use measurements only (the monotherapy edge is the
# measured curve, linearly interpolated in log dose, never a fitted Hill
# curve), so the criterion stays independent of the comparator it scores.
def line_plateau(values, doses, edge_x, edge_v, fall, flat, floor):
    """
    One line of a matrix, ordered by increasing dose of the escalated drug
    (NaN = unmeasured). `edge_x`/`edge_v` are that drug's measured monotherapy
    curve (log10 M doses, replicate-averaged viability).

    Flags the line when all four hold:
      1. real response first: v[0] - v[-2] >= fall
      2. flat top step:       |v[-1] - v[-2]| <= flat
      3. sub-maximal:         mean(v[-2:]) >= floor  (complete kill does not count)
      4. edge still active:   the measured monotherapy curve of the escalated
                              drug falls by >= fall over that same dose step

    Returns (flagged, passed_123, plateau_level, edge_fall, edge_mode).

    `passed_123` is True when conditions 1-3 hold regardless of condition 4,
    which defines the inert-edge control: lines that plateau but whose
    monotherapy edge has itself stopped falling. Those plateaus ARE within
    the additive model class, so the comparator should not be penalised on
    them. Contrasting the two groups separates structural failure of
    additivity from measurement noise, since conditions 1 and 4 both key off
    measured values the comparator is fitted to.

    `edge_mode` is 0 if both plateau-step doses were measured on the
    monotherapy curve, 1 if the edge was interpolated between measured doses
    (O'Neil, whose monotherapy sits on a different dose grid), 2 if a dose
    fell outside the measured range and np.interp clamped to an endpoint.
    """
    ok = ~np.isnan(values)
    v, x = values[ok], np.asarray(doses, dtype=float)[ok]
    if len(v) < 3:
        return False, False, np.nan, np.nan, 0
    if abs(v[-1] - v[-2]) > flat:            # 2. top step must be flat
        return False, False, np.nan, np.nan, 0
    if v[0] - v[-2] < fall:                  # 1. must have really responded first
        return False, False, np.nan, np.nan, 0
    level = float(v[-2:].mean())
    if level < floor:                        # 3. not just complete kill
        return False, False, level, np.nan, 0
    if edge_x is None or len(edge_x) < 2:    # 4. needs a monotherapy edge
        return False, True, level, np.nan, 0
    x0, x1 = x[-2], x[-1]
    tol = 1e-3  # edge doses are rounded to 3 dp; matrix doses are not
    if x0 < edge_x[0] - tol or x1 > edge_x[-1] + tol:
        edge_mode = 2
    elif np.abs(edge_x - x0).min() <= tol and np.abs(edge_x - x1).min() <= tol:
        edge_mode = 0
    else:
        edge_mode = 1
    e0, e1 = np.interp([x0, x1], edge_x, edge_v)
    edge_fall = float(e0 - e1)
    return bool(edge_fall >= fall), True, level, edge_fall, edge_mode


def matrix_plateau(mat, row_doses, col_doses, edge_a, edge_b, fall, flat, floor):
    """
    mat: rows = increasing conc_row (drug A), cols = increasing conc_col (drug B).
    Escalating along a row varies drug B, so it is scored against B's edge.
    edge_a/edge_b are (x, v) measured monotherapy curves, or None.

    Returns (n_lines, n_flagged_lines, n_lines_passing_123, min_plateau_level,
    max_edge_fall, edge_mode), edge_mode being the worst (largest) edge_mode
    over the flagged lines. n_lines_passing_123 counts lines that plateau on
    conditions 1-3 whether or not condition 4 holds; a matrix with
    n_lines_passing_123 > 0 and n_flagged_lines == 0 is an inert-edge control.
    """
    lines = ([(mat[i, :], col_doses, edge_b) for i in range(mat.shape[0])]
             + [(mat[:, j], row_doses, edge_a) for j in range(mat.shape[1])])
    n_lines = n_flag = n_123 = worst_mode = 0
    level, edge_fall = np.nan, np.nan
    for line, doses, edge in lines:
        if np.sum(~np.isnan(line)) < 3:
            continue
        n_lines += 1
        ex, ev = edge if edge is not None else (None, None)
        flagged, p123, lv, ef, mode = line_plateau(line, doses, ex, ev, fall, flat, floor)
        n_123 += p123
        if flagged:
            n_flag += 1
            worst_mode = max(worst_mode, mode)
            level = lv if np.isnan(level) else min(level, lv)
            edge_fall = ef if np.isnan(edge_fall) else max(edge_fall, ef)
    return n_lines, n_flag, n_123, level, edge_fall, worst_mode


def measured_edge_curves(df, viab_params, conc_params):
    """
    The measured monotherapy curve behind each matrix edge, for condition 4.

    Returns {(dataset, group): ((xa, va), (xb, vb))}, each curve being the
    replicate-averaged viability of that drug in that cell line, restricted to
    the batches the matrix was measured in (O'Neil; ALMANAC has none), sorted
    by log10 dose. ALMANAC monotherapy is measured at exactly the matrix doses,
    so no interpolation happens there; O'Neil's 8-point monotherapy grid is
    interpolated to the matrix doses.
    """
    d = denormalize(df, viab_params, conc_params)
    d["dataset"] = dataset_labels(d)
    d["batch"] = d["BatchID"].fillna(-1.0)
    mono, combo = d[d["is_mono"] == 1], d[d["is_mono"] == 0]

    curves = {}
    for key, g in mono.groupby(["dataset", "drug_row", "cell_line_name", "batch"], sort=False):
        s = g.groupby(g["log_a"].round(3)).v.mean().sort_index()
        curves[key] = (s.index.to_numpy(float), s.to_numpy(float))

    def pooled(ds, drug, cell, batches):
        parts = [curves[(ds, drug, cell, b)] for b in batches if (ds, drug, cell, b) in curves]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        s = pd.Series(np.concatenate([p[1] for p in parts]),
                      index=np.concatenate([p[0] for p in parts])).groupby(level=0).mean().sort_index()
        return s.index.to_numpy(float), s.to_numpy(float)

    first = combo.groupby(["dataset", "group"], sort=False)[["drug_row", "drug_col", "cell_line_name"]].first()
    batches = combo.groupby(["dataset", "group"], sort=False)["batch"].agg(lambda s: tuple(sorted(set(s))))
    out = {}
    for (ds, grp), da, db, cell in zip(first.index, first["drug_row"], first["drug_col"],
                                       first["cell_line_name"]):
        bt = batches[(ds, grp)]
        out[(ds, grp)] = (pooled(ds, da, cell, bt), pooled(ds, db, cell, bt))
    return out


# --------------------------------------------------------------------------- #
# Hill surface comparator
# --------------------------------------------------------------------------- #
LN10 = np.log(10.0)


def _hill_terms(p, a, b):
    T, S, ca, ha, cb, hb = p
    ga = 1.0 / (1.0 + 10.0 ** np.clip(ha * (a - ca), -50, 50))
    gb = 1.0 / (1.0 + 10.0 ** np.clip(hb * (b - cb), -50, 50))
    return ga, gb


def hill_surface(p, a, b):
    ga, gb = _hill_terms(p, a, b)
    return p[0] - p[1] * (1.0 - ga * gb)


def hill_jacobian(p, a, b):
    T, S, ca, ha, cb, hb = p
    ga, gb = _hill_terms(p, a, b)
    da = LN10 * ga * (1.0 - ga)  # = -d ga / d u, u = ha (a - ca)
    db = LN10 * gb * (1.0 - gb)
    return np.column_stack([
        np.ones_like(a), -(1.0 - ga * gb),
        S * gb * da * ha, -S * gb * da * (a - ca),
        S * ga * db * hb, -S * ga * db * (b - cb),
    ])


def fit_hill_surface(a, b, v):
    """Fit the Hill surface to one matrix. Returns (predictions, success)."""
    lo_a, hi_a, lo_b, hi_b = a.min(), a.max(), b.min(), b.max()
    lower = [-1.0, 0.0, lo_a - 4, 0.0, lo_b - 4, 0.0]
    upper = [3.0, 4.0, hi_a + 4, 10.0, hi_b + 4, 10.0]
    x0 = [float(np.clip(v.max(), -0.99, 2.99)), float(np.clip(v.max() - v.min(), 0.01, 3.99)),
          (lo_a + hi_a) / 2, 1.0, (lo_b + hi_b) / 2, 1.0]
    try:
        res = least_squares(lambda p: hill_surface(p, a, b) - v, x0,
                            jac=lambda p: hill_jacobian(p, a, b), bounds=(lower, upper),
                            method="trf", max_nfev=200, ftol=1e-6, xtol=1e-6, gtol=1e-6)
    except Exception:
        return np.full_like(v, np.nan), False
    return hill_surface(res.x, a, b), bool(res.status > 0)


def hill_curve(p, x):
    """Monotherapy Hill curve with top fixed at 1: E + (1 - E) / (1 + 10^(h (x - logC)))."""
    E, c, h = p
    return E + (1.0 - E) / (1.0 + 10.0 ** np.clip(h * (x - c), -50, 50))


def fit_hill_curve(task):
    """Fit one monotherapy curve. task = (x log10 M, v). Returns (params, success)."""
    x, v = task
    lo, hi = x.min(), x.max()
    x0 = [float(np.clip(v.min(), -0.99, 1.49)), (lo + hi) / 2, 1.0]
    try:
        res = least_squares(lambda p: hill_curve(p, x) - v, x0,
                            bounds=([-1.0, lo - 4, 0.0], [1.5, hi + 4, 10.0]),
                            method="trf", max_nfev=500)
    except Exception:
        return None, False
    return tuple(res.x), bool(res.status > 0)


def bliss_surface(pa, pb, a, b):
    """Bliss independence: v = v_A(a) * v_B(b)."""
    return hill_curve(pa, a) * hill_curve(pb, b)


def _log_dose_for_effect(p, y):
    """
    log10 dose at which a Hill curve (top 1) reaches viability y; +inf where the
    drug never reaches y (y <= E, or the curve is flat/increasing).
    """
    E, c, h = p
    out = np.full_like(y, np.inf)
    if E >= 1.0 or h <= 1e-8:
        return out
    ok = (y > E) & (y < 1.0)
    out[ok] = c + np.log10((1.0 - y[ok]) / (y[ok] - E)) / h
    out[y >= 1.0] = -np.inf
    return out


def loewe_surface(pa, pb, a, b, n_iter=60):
    """
    Loewe additivity: the viability y solving a / A(y) + b / B(y) = 1, where
    A(y), B(y) are the single-drug doses giving viability y (from the Hill
    curves). A drug that cannot reach y contributes 0 (A(y) = inf), the usual
    convention for partial agonists. The left side increases monotonically
    with y, so y is found by bisection on (min(E_A, E_B, 1), 1).
    Drugs with E >= 1 or h = 0 (no inhibition) are treated as inactive.
    """
    n = len(a)
    lo = np.full(n, min(pa[0], pb[0], 1.0))
    hi = np.ones(n)
    if lo[0] >= 1.0:  # neither drug inhibits
        return hi
    for _ in range(n_iter):
        y = (lo + hi) / 2
        with np.errstate(over="ignore"):
            s = 10.0 ** (a - _log_dose_for_effect(pa, y)) + 10.0 ** (b - _log_dose_for_effect(pb, y))
        too_little_effect = s > 1.0  # combined dose exceeds what y requires -> true y is lower
        hi = np.where(too_little_effect, y, hi)
        lo = np.where(too_little_effect, lo, y)
    return (lo + hi) / 2


ADDITIVITY = {"bliss": bliss_surface, "loewe": loewe_surface}


EDGE_SCOPES = ("matrix", "pooled")


def _dose_key(x):
    """log10 molar dose rounded so the conc_row and conc_col normalizations of one dose match."""
    return np.round(np.asarray(x, dtype=float), 3)


def _per_group_sets(combo, col):
    """Sorted tuple of the distinct values of `col` in each (dataset, group)."""
    u = combo[["dataset", "group", col]].drop_duplicates().sort_values(col)
    return u.groupby(["dataset", "group"], sort=False)[col].agg(tuple)


def fit_mono_edges(df, viab_params, conc_params, scope="matrix", n_jobs=1):
    """
    Fit Hill curves to the monotherapy edges of every combination matrix in
    `df` (see --edge_scope in the module docstring). Monotherapy rows store
    the drug in drug_row, so conc_row is its dose. Monotherapy rows from any
    fold are used: the comparator is trained on nothing else, and it never
    sees the combination cells it is scored on.

    Returns (edge_fits, stats): edge_fits = {(dataset, group): (params_A,
    params_B)}, params = (E, logC, h); matrices for which a drug has no
    monotherapy data are omitted.
    """
    if scope not in EDGE_SCOPES:
        raise ValueError(f"scope must be one of {EDGE_SCOPES}")
    d = denormalize(df, viab_params, conc_params)
    d["dataset"] = dataset_labels(d)
    d["batch"] = d["BatchID"].fillna(-1.0)  # ALMANAC has no batches
    d["ka"], d["kb"] = _dose_key(d["log_a"]), _dose_key(d["log_b"])
    mono, combo = d[d["is_mono"] == 1], d[d["is_mono"] == 0]

    curves = mono.groupby(["dataset", "drug_row", "cell_line_name"], sort=False).indices
    m_x, m_v = mono["log_a"].to_numpy(float), mono["v"].to_numpy(float)
    m_k, m_batch = mono["ka"].to_numpy(float), mono["batch"].to_numpy(float)

    first = combo.groupby(["dataset", "group"], sort=False)[["drug_row", "drug_col", "cell_line_name"]].first()
    batches = _per_group_sets(combo, "batch").reindex(first.index)
    doses_a = _per_group_sets(combo, "ka").reindex(first.index)
    doses_b = _per_group_sets(combo, "kb").reindex(first.index)

    edge_idx, edge_key_of = {}, {}  # edge key -> monotherapy row indices; (matrix key) -> its edge key
    stats = {"edges_at_matrix_doses": 0, "edges_full_curve": 0, "edges_missing": 0}

    def edge_key(ds, drug, cell, grp_batches, grp_doses):
        pre = (ds, drug, cell) + ((grp_batches, grp_doses) if scope == "matrix" else ())
        if pre in edge_key_of:
            return edge_key_of[pre]
        idx = curves.get((ds, drug, cell))
        key = None
        if idx is not None and scope == "matrix":
            idx = idx[np.isin(m_batch[idx], grp_batches)]
            at_doses = idx[np.isin(m_k[idx], grp_doses)]
            if len(idx) and np.isin(grp_doses, m_k[at_doses]).all():
                idx, key = at_doses, pre  # monotherapy was measured at every matrix dose
            elif len(idx):
                key = (ds, drug, cell, grp_batches, None)  # different dose grid: whole same-batch curve
        elif idx is not None:
            key = pre
        if key is not None and len(idx) and key not in edge_idx:
            edge_idx[key] = idx
        edge_key_of[pre] = key if key is not None and len(idx) else None
        return edge_key_of[pre]

    pairs = {}
    for (ds, grp), da, db, cell, bt, xa, xb in zip(
        first.index, first["drug_row"], first["drug_col"], first["cell_line_name"],
        batches, doses_a, doses_b,
    ):
        ka, kb = edge_key(ds, da, cell, bt, xa), edge_key(ds, db, cell, bt, xb)
        for k in (ka, kb):
            if k is None:
                stats["edges_missing"] += 1
            elif scope == "matrix" and k[-1] is not None:
                stats["edges_at_matrix_doses"] += 1
            else:
                stats["edges_full_curve"] += 1
        if ka is not None and kb is not None:
            pairs[(ds, grp)] = (ka, kb)

    keys = list(edge_idx)
    tasks = [(m_x[edge_idx[k]], m_v[edge_idx[k]]) for k in keys]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            fits = list(ex.map(fit_hill_curve, tasks, chunksize=64))
    else:
        fits = [fit_hill_curve(t) for t in tasks]
    params = {k: p for k, (p, ok) in zip(keys, fits) if p is not None}
    stats["n_curves_fitted"] = len(params)
    stats["n_curve_fit_failures"] = len(keys) - len(params)
    edge_fits = {m: (params[ka], params[kb]) for m, (ka, kb) in pairs.items()
                 if ka in params and kb in params}
    return edge_fits, stats


def build_matrix_axes(row_conc, col_conc, v):
    """Replicate-averaged matrix plus its dose axes (increasing log10 M)."""
    r_vals, r_idx = np.unique(row_conc, return_inverse=True)
    c_vals, c_idx = np.unique(col_conc, return_inverse=True)
    total = np.zeros((len(r_vals), len(c_vals)))
    count = np.zeros_like(total)
    np.add.at(total, (r_idx, c_idx), v)
    np.add.at(count, (r_idx, c_idx), 1)
    with np.errstate(invalid="ignore"):
        return total / count, r_vals, c_vals  # NaN where unmeasured


def build_matrix(row_conc, col_conc, v):
    """Replicate-averaged matrix; rows/cols ordered by increasing concentration."""
    return build_matrix_axes(row_conc, col_conc, v)[0]


def process_matrix(task):
    """
    Worker: flag one matrix (rebound and plateau) and compute the Hill comparator.
    edges = (params_A, params_B) -> additive surface from monotherapy fits
            (no fit to the matrix itself); None -> in-sample Hill surface fit.
    meas_edges = ((xa, va), (xb, vb)) measured monotherapy curves for the
            plateau criterion's condition 4, or None to skip the plateau test.
    """
    (a, b, v, delta, min_fall, mode, edges, additivity, meas_edges, plateau) = task
    mat, r_vals, c_vals = build_matrix_axes(a, b, v)
    n_lines, n_flag, max_rise = matrix_rebound(mat, delta, min_fall)

    p_flag = p_123 = p_mode = 0
    p_level = p_edge_fall = np.nan
    if plateau is not None and meas_edges is not None:
        _, p_flag, p_123, p_level, p_edge_fall, p_mode = matrix_plateau(
            mat, r_vals, c_vals, meas_edges[0], meas_edges[1], *plateau)

    reb = (mat.shape, n_lines, n_flag, max_rise)
    plat = (p_flag, p_123, p_level, p_edge_fall, p_mode)
    if mode == "mono_edges":
        if edges is None:
            return reb, plat, np.nan, False
        hill_pred, ok = ADDITIVITY[additivity](edges[0], edges[1], a, b), True
    else:
        hill_pred, ok = fit_hill_surface(a, b, v)
    return reb, plat, float(np.sum((hill_pred - v) ** 2)), ok


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def attach_predictions(test_df, pred_path):
    """Attach `predicted_viability` (normalized units) from a predictions CSV."""
    preds = pd.read_csv(pred_path, dtype={"drug_row": str, "drug_col": str})
    if "predicted_viability" not in preds:
        raise ValueError(f"{pred_path} has no 'predicted_viability' column.")
    out = test_df.copy()
    if "orig_index" in preds:
        s = preds.set_index("orig_index")["predicted_viability"]
        out["predicted_viability"] = s.reindex(out.index).values
        if out["predicted_viability"].isna().any():
            raise ValueError(f"{pred_path} is missing predictions for some test rows.")
        return out
    if len(preds) != len(out):
        raise ValueError(f"{pred_path} has {len(preds)} rows but the test set has {len(out)}; "
                         "add an 'orig_index' column or use a file in test-set order.")
    for col in ["group", "drug_row", "cell_line_name"]:
        if col in preds and not (preds[col].fillna("").values == out[col].fillna("").values).all():
            raise ValueError(f"{pred_path}: column '{col}' does not match the test set row order.")
    if not np.allclose(preds["viability"].values, out["viability"].values, equal_nan=True):
        raise ValueError(f"{pred_path}: 'viability' does not match the test set row order.")
    out["predicted_viability"] = preds["predicted_viability"].values
    return out


def analyze_fold(test_df, viab_params, conc_params, delta, min_fall=0.0, n_jobs=1,
                 mode="mono_edges", edge_fits=None, additivity="bliss",
                 meas_edges=None, plateau=None):
    """
    Return a per-matrix table for the combination matrices of one test fold.
    Errors are in raw viability units.

    plateau = (fall, flat, floor) enables the plateau criterion, which also
    needs `meas_edges` from measured_edge_curves().
    """
    df = denormalize(test_df, viab_params, conc_params)
    df["dataset"] = dataset_labels(df)
    combo = df[df["is_mono"] == 0]
    a_all = combo["log_a"].to_numpy(dtype=float)
    b_all = combo["log_b"].to_numpy(dtype=float)
    v_all = combo["v"].to_numpy(dtype=float)
    sq_err = ((combo["pred_v"].to_numpy(dtype=float) - v_all) ** 2) if "pred_v" in combo else None

    groups = combo.groupby(["dataset", "group"], sort=False).indices
    keys = list(groups.keys())
    if mode == "mono_edges" and edge_fits is None:
        raise ValueError("mode='mono_edges' needs edge_fits from fit_mono_edges().")
    if plateau is not None and meas_edges is None:
        raise ValueError("plateau needs meas_edges from measured_edge_curves().")
    tasks = []
    for key, i in groups.items():
        edges = edge_fits.get(key) if mode == "mono_edges" else None
        me = meas_edges.get(key) if meas_edges is not None else None
        tasks.append((a_all[i], b_all[i], v_all[i], delta, min_fall, mode, edges, additivity,
                      me, plateau))

    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            results = list(ex.map(process_matrix, tasks, chunksize=256))
    else:
        results = [process_matrix(t) for t in tasks]

    rows = []
    for (ds, grp), idx, ((shape, n_lines, n_flag, max_rise),
                         (p_flag, p_123, p_level, p_edge_fall, p_mode), hill_sse, ok) in zip(
        keys, groups.values(), results
    ):
        rows.append({
            "dataset": ds, "group": grp, "n_points": len(idx),
            "n_conc_row": shape[0], "n_conc_col": shape[1],
            "n_lines": n_lines, "n_flagged_lines": n_flag, "max_rebound": max_rise,
            "nonmonotonic": n_flag > 0,
            "n_plateau_lines": p_flag, "plateau": p_flag > 0,
            "n_plateau123_lines": p_123,
            "plateau_inert_edge": (p_123 > 0) and (p_flag == 0),
            "plateau_level": p_level, "plateau_edge_fall": p_edge_fall,
            "plateau_edge_mode": p_mode,
            "model_sse": float(sq_err[idx].sum()) if sq_err is not None else np.nan,
            "hill_sse": hill_sse, "hill_success": ok,
        })
    return pd.DataFrame(rows)


def summarize(matrices, total_rows, viab_std):
    """Summary statistics for one set of matrices (e.g. one fold and dataset)."""
    flagged = matrices[matrices["nonmonotonic"]]
    rest = matrices[~matrices["nonmonotonic"]]
    # Both methods are scored on the same matrices: those with a Hill prediction.
    scored = matrices["hill_sse"].notna()
    flagged_s = flagged[scored[flagged.index]]

    def mse(sub, col):
        sub = sub[sub["hill_sse"].notna()]
        n = sub["n_points"].sum()
        return float(sub[col].sum() / n) if n and sub[col].notna().all() else np.nan

    out = {
        "n_test_rows": int(total_rows),
        "n_combo_matrices": len(matrices),
        "n_nonmonotonic": len(flagged),
        "frac_of_combo_matrices": len(flagged) / len(matrices) if len(matrices) else np.nan,
        "n_nonmonotonic_rows": int(flagged["n_points"].sum()),
        "frac_of_test_rows": flagged["n_points"].sum() / total_rows if total_rows else np.nan,
        "hill_fit_failures": int((~matrices["hill_success"]).sum()),
        "n_nonmonotonic_scored": len(flagged_s),
    }
    subsets = [("nonmono", flagged), ("mono", rest), ("all", matrices)]

    if "plateau" in matrices:
        plat = matrices[matrices["plateau"]]
        plat_s = plat[scored[plat.index]]
        out.update({
            "n_plateau": len(plat),
            "frac_plateau_of_combo_matrices": len(plat) / len(matrices) if len(matrices) else np.nan,
            "n_plateau_rows": int(plat["n_points"].sum()),
            "frac_plateau_of_test_rows": plat["n_points"].sum() / total_rows if total_rows else np.nan,
            "n_plateau_scored": len(plat_s),
            "n_plateau_edge_interpolated": int(plat["plateau_edge_mode"].eq(1).sum()),
            "n_plateau_edge_extrapolated": int(plat["plateau_edge_mode"].eq(2).sum()),
            "median_plateau_level": float(plat["plateau_level"].median()) if len(plat) else np.nan,
            "n_plateau_and_nonmono": int((matrices["plateau"] & matrices["nonmonotonic"]).sum()),
        })
        out["frac_plateau_model_beats_hill"] = (
            float((plat_s["model_sse"] < plat_s["hill_sse"]).mean())
            if len(plat_s) and plat_s["model_sse"].notna().all() else np.nan)
        ctrl = matrices[matrices["plateau_inert_edge"]]
        ctrl_s = ctrl[scored[ctrl.index]]
        out.update({
            "n_plateau_inert_edge": len(ctrl),
            "n_plateau_inert_edge_rows": int(ctrl["n_points"].sum()),
            "frac_inert_edge_model_beats_hill": (
                float((ctrl_s["model_sse"] < ctrl_s["hill_sse"]).mean())
                if len(ctrl_s) and ctrl_s["model_sse"].notna().all() else np.nan),
        })
        subsets += [("plateau", plat), ("noplateau", matrices[~matrices["plateau"]]),
                    ("inert_edge", ctrl)]

    for name, sub in subsets:
        for who in ["model", "hill"]:
            m = mse(sub, f"{who}_sse")
            out[f"{who}_mse_{name}"] = m
            out[f"{who}_rmse_{name}"] = np.sqrt(m)
            out[f"{who}_mse_normalized_{name}"] = m / viab_std ** 2
    if len(flagged_s) and flagged_s["model_sse"].notna().all():
        out["frac_nonmono_model_beats_hill"] = float((flagged_s["model_sse"] < flagged_s["hill_sse"]).mean())
    else:
        out["frac_nonmono_model_beats_hill"] = np.nan
    return out


def print_summary(label, s):
    print(f"\n=== {label} ===")
    print(f"  Non-monotonic surfaces: {s['n_nonmonotonic']} / {s['n_combo_matrices']} combination matrices "
          f"({100 * s['frac_of_combo_matrices']:.2f}%)")
    print(f"  Their measurements:     {s['n_nonmonotonic_rows']} / {s['n_test_rows']} test rows "
          f"({100 * s['frac_of_test_rows']:.2f}%)")
    print(f"  RMSE (raw viability) on non-monotonic subset: model = {s['model_rmse_nonmono']:.4f}, "
          f"Hill = {s['hill_rmse_nonmono']:.4f}")
    print(f"  RMSE (raw viability) on monotonic subset:     model = {s['model_rmse_mono']:.4f}, "
          f"Hill = {s['hill_rmse_mono']:.4f}")
    print(f"  Fraction of non-monotonic surfaces where model beats Hill: "
          f"{s['frac_nonmono_model_beats_hill']:.3f} "
          f"(over {s['n_nonmonotonic_scored']} surfaces with a Hill prediction)")
    if "n_plateau" in s:
        print(f"  Plateau surfaces:       {s['n_plateau']} / {s['n_combo_matrices']} combination matrices "
              f"({100 * s['frac_plateau_of_combo_matrices']:.2f}%)")
        print(f"  Their measurements:     {s['n_plateau_rows']} / {s['n_test_rows']} test rows "
              f"({100 * s['frac_plateau_of_test_rows']:.2f}%)")
        print(f"  RMSE (raw viability) on plateau subset:    model = {s['model_rmse_plateau']:.4f}, "
              f"Hill = {s['hill_rmse_plateau']:.4f}")
        print(f"  RMSE (raw viability) on no-plateau subset: model = {s['model_rmse_noplateau']:.4f}, "
              f"Hill = {s['hill_rmse_noplateau']:.4f}")
        print(f"  Fraction of plateau surfaces where model beats Hill: "
              f"{s['frac_plateau_model_beats_hill']:.3f} (over {s['n_plateau_scored']} scored)")
        print(f"  Median plateau level: {s['median_plateau_level']:.3f}; "
              f"also flagged as non-monotonic: {s['n_plateau_and_nonmono']}; "
              f"edge interpolated: {s['n_plateau_edge_interpolated']}, "
              f"extrapolated: {s['n_plateau_edge_extrapolated']}")
        print(f"  INERT-EDGE CONTROL (conditions 1-3 pass, condition 4 FAILS): "
              f"{s['n_plateau_inert_edge']} surfaces, {s['n_plateau_inert_edge_rows']} cells")
        print(f"    RMSE: model = {s['model_rmse_inert_edge']:.4f}, "
              f"Hill = {s['hill_rmse_inert_edge']:.4f}  "
              f"(model beats Hill on {s['frac_inert_edge_model_beats_hill']:.3f})")
    if s["hill_fit_failures"]:
        print(f"  Matrices without a converged Hill prediction: {s['hill_fit_failures']}")


def run_nonmonotonic(df, folds, args):
    viab_params = read_params(VIABILITY_PARAMS)
    conc_params = read_params(CONC_PARAMS)
    viab_std = viab_params["viability"]["std"]

    pooled, median, n_cells = almanac_replicate_sigma(df, viab_params)
    sigma = args.sigma if args.sigma is not None else pooled
    delta = max(args.sigma_multiplier * sigma, 0.10)
    print(f"ALMANAC replicate SD from {n_cells} replicated cells: pooled = {pooled:.4f}, "
          f"median = {median:.4f}")
    print(f"sigma = {sigma:.4f}{' (user supplied)' if args.sigma is not None else ' (pooled)'}  ->  "
          f"delta = max({args.sigma_multiplier:g} sigma, 0.10) = {delta:.4f} (raw viability units)")

    edge_fits = None
    comparator = args.hill_mode
    if args.hill_mode == "mono_edges":
        comparator = f"mono_edges_{args.edge_scope}_{args.additivity}"
        print(f"Fitting Hill curves to the monotherapy edges of each matrix "
              f"(edge scope: {args.edge_scope})...", flush=True)
        edge_fits, st = fit_mono_edges(df, viab_params, conc_params, args.edge_scope, args.n_jobs)
        print(f"  {st['n_curves_fitted']} distinct edge curves fitted "
              f"({st['n_curve_fit_failures']} failed); drug edges fitted at the matrix doses only: "
              f"{st['edges_at_matrix_doses']}, on the whole same-batch curve: {st['edges_full_curve']}, "
              f"without monotherapy data: {st['edges_missing']}")
    print(f"Hill comparator: {comparator}")

    meas_edges, plateau = None, None
    if args.plateau:
        plateau = (args.plateau_fall_sigma * sigma, args.plateau_flat_sigma * sigma, args.plateau_floor)
        print(f"Plateau criterion: fall >= {plateau[0]:.4f} ({args.plateau_fall_sigma:g} sigma), "
              f"top step flat within {plateau[1]:.4f} ({args.plateau_flat_sigma:g} sigma), "
              f"level >= {plateau[2]:g}, measured monotherapy edge still falling >= {plateau[0]:.4f}")
        print("Collecting measured monotherapy edge curves...", flush=True)
        meas_edges = measured_edge_curves(df, viab_params, conc_params)
        n_both = sum(1 for e in meas_edges.values() if e[0] is not None and e[1] is not None)
        print(f"  {n_both} / {len(meas_edges)} matrices have a measured curve for both drugs")

    all_matrices, all_totals, summaries = [], {}, []
    for outer_fold, test_df in get_outer_test_sets(df):
        if folds is not None and outer_fold not in folds:
            continue
        if args.predictions:
            pred_path = args.predictions.format(fold=outer_fold)
            if os.path.exists(pred_path):
                test_df = attach_predictions(test_df, pred_path)
            else:
                warnings.warn(f"No predictions for fold {outer_fold} at {pred_path}; "
                              "model errors will be NaN.")
        print(f"\nAnalyzing outer fold {outer_fold} ({len(test_df)} test rows)...", flush=True)
        mats = analyze_fold(test_df, viab_params, conc_params, delta, args.min_fall, args.n_jobs,
                            args.hill_mode, edge_fits, args.additivity, meas_edges, plateau)
        mats.insert(0, "fold", outer_fold)
        path = os.path.join(args.out_dir, f"nonmonotonic_fold_{outer_fold}_matrices.csv")
        mats.to_csv(path, index=False)
        print(f"Per-matrix results -> {path}")

        ds = dataset_labels(test_df)
        subsets = {"all": (mats, len(test_df))}
        if args.split_by_dataset:
            for name in ["oneil", "almanac"]:
                subsets[name] = (mats[mats["dataset"] == name], int((ds == name).sum()))
        for name, (m, total) in subsets.items():
            s = summarize(m, total, viab_std)
            print_summary(f"Fold {outer_fold} / {name}", s)
            summaries.append({"fold": outer_fold, "subset": name, **s})
            all_totals[name] = all_totals.get(name, 0) + total
        all_matrices.append(mats)

    if len(all_matrices) > 1:
        mats = pd.concat(all_matrices, ignore_index=True)
        for name, total in all_totals.items():
            m = mats if name == "all" else mats[mats["dataset"] == name]
            s = summarize(m, total, viab_std)
            print_summary(f"All folds / {name}", s)
            summaries.append({"fold": "all", "subset": name, **s})

    summary = pd.DataFrame(summaries)
    summary.insert(2, "sigma", sigma)
    summary.insert(3, "delta", delta)
    summary.insert(4, "comparator", comparator)
    path = os.path.join(args.out_dir, "nonmonotonic_summary.csv")
    summary.to_csv(path, index=False)
    print(f"\nSummary -> {path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def export_test_sets(df, folds, args):
    for outer_fold, test in get_outer_test_sets(df, args.split_by_dataset):
        if folds is not None and outer_fold not in folds:
            continue
        parts = test if args.split_by_dataset else {None: test}
        for name, part in parts.items():
            suffix = f"_{name}" if name else ""
            path = os.path.join(args.out_dir, f"test_fold_{outer_fold}{suffix}.csv")
            # index_label keeps the row index in the full dataset for traceability
            part.to_csv(path, index_label="orig_index")
            n_mono = int(part["is_mono"].sum())
            print(f"Fold {outer_fold}{' ' + name if name else ''}: {len(part)} rows "
                  f"({n_mono} mono, {len(part) - n_mono} combo) -> {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export the outer-fold test sets of DeepViability nested CV and "
                    "optionally analyze non-monotonic dose-response surfaces."
    )
    parser.add_argument("--data", default=ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED,
                        help="Path to the grouped dataset CSV.")
    parser.add_argument("--out_dir", required=True,
                        help="Directory to write outputs to.")
    parser.add_argument("--folds", type=int, nargs="+", default=None,
                        help="Outer folds to process (0-based). Default: all.")
    parser.add_argument("--split_by_dataset", action="store_true",
                        help="Separate outputs into O'Neil (has BatchID) and ALMANAC (no BatchID).")
    parser.add_argument("--skip_export", action="store_true",
                        help="Do not write the test-set CSVs.")

    nm = parser.add_argument_group("non-monotonic response analysis")
    nm.add_argument("--nonmonotonic", action="store_true",
                    help="Flag non-monotonic surfaces and compare model vs Hill-surface error.")
    nm.add_argument("--predictions", default=None,
                    help="Model predictions CSV per fold; may contain '{fold}', "
                         "e.g. './preds/fold_{fold}.csv'. Without it only counts and Hill errors are reported.")
    nm.add_argument("--sigma", type=float, default=None,
                    help="Override the ALMANAC replicate SD (raw viability units).")
    nm.add_argument("--sigma_multiplier", type=float, default=3.0,
                    help="delta = max(sigma_multiplier * sigma, 0.10). Default 3.")
    nm.add_argument("--min_fall", type=float, default=0.0,
                    help="A 'fall' is a first difference < -min_fall (default 0: any decrease).")
    nm.add_argument("--hill_mode", choices=["mono_edges", "in_sample"], default="mono_edges",
                    help="mono_edges (default): fit Hill curves to each drug's monotherapy "
                         "data in the same cell line and dataset, combine them with Bliss "
                         "independence, score on the combination cells. in_sample: fit a Hill "
                         "surface to the matrix itself (sees the cells it is scored on).")
    nm.add_argument("--additivity", choices=list(ADDITIVITY), default="bliss",
                    help="How mono_edges combines the two monotherapy Hill curves.")
    nm.add_argument("--edge_scope", choices=list(EDGE_SCOPES), default="matrix",
                    help="matrix (default): fit each drug's Hill curve only to the monotherapy "
                         "edge of the matrix (same batch; the matrix doses where measured). "
                         "pooled: one curve per (dataset, drug, cell line) over all monotherapy data.")
    nm.add_argument("--n_jobs", type=int, default=os.cpu_count(),
                    help="Processes for Hill-surface fitting.")

    pl = parser.add_argument_group("plateau analysis")
    pl.add_argument("--plateau", action="store_true",
                    help="Also flag plateau surfaces: a line that stops responding (top step flat) "
                         "after a real fall, at a sub-maximal level, while the measured monotherapy "
                         "edge of the escalated drug is still falling. The last condition is what "
                         "an additive surface built from the edges cannot reproduce.")
    pl.add_argument("--plateau_fall_sigma", type=float, default=3.0,
                    help="Required fall before the plateau, and required fall of the monotherapy "
                         "edge over the plateau step, in units of sigma. Default 3.")
    pl.add_argument("--plateau_flat_sigma", type=float, default=1.0,
                    help="A top step counts as flat when |dv| <= this many sigma. Default 1.")
    pl.add_argument("--plateau_floor", type=float, default=0.25,
                    help="Minimum plateau viability, so complete kill does not count (Hill's "
                         "bottom asymptote handles that legitimately). Default 0.25.")
    args = parser.parse_args()

    if args.predictions and "{fold}" not in args.predictions and (args.folds is None or len(args.folds) > 1):
        parser.error("--predictions without '{fold}' can only be used with a single --folds value.")

    os.makedirs(args.out_dir, exist_ok=True)
    df = load_data(args.data)
    if (args.split_by_dataset or args.nonmonotonic) and "BatchID" not in df.columns:
        raise ValueError("A 'BatchID' column is needed to tell the datasets apart.")

    if not args.skip_export:
        export_test_sets(df, args.folds, args)
    if args.nonmonotonic:
        run_nonmonotonic(df, args.folds, args)


if __name__ == "__main__":
    main()
