#!/usr/bin/env python3
"""
Does the model reproduce the non-monotonic rebounds it is scored on?

Applies the same criterion as get_outer_test_sets.py (rise > delta following
an earlier fall along a row or column, delta = max(k * sigma, 0.10)) to the
model's predicted surfaces and compares with the measured ones, per line
(row/column) and per matrix. Monotone Hill/Bliss/Loewe baselines can never
produce a rebound, so they would score 0 sensitivity by construction.

Usage:
    python rebound_in_predictions.py \
        --predictions "./out/predictions/single_head_fold_{fold}_predictions.csv" \
        --out ./out/rebound_in_predictions.csv
"""

import argparse

import numpy as np
import pandas as pd

from get_outer_test_sets import (CONC_PARAMS, VIABILITY_PARAMS, almanac_replicate_sigma,
                                 attach_predictions, build_matrix, dataset_labels, denormalize,
                                 get_outer_test_sets, load_data, read_params)


def line_steps(values, delta, min_fall=0.0):
    """Return (diffs, flagged-step mask) for one line, NaNs dropped."""
    d = np.diff(values)
    prior_fall = np.concatenate([[False], np.logical_or.accumulate(d[:-1] < -min_fall)])
    return d, (d > delta) & prior_fall


def analyze(test_df, viab_params, conc_params, delta):
    df = denormalize(test_df, viab_params, conc_params)
    df["dataset"] = dataset_labels(df)
    combo = df[df["is_mono"] == 0]
    a, b = combo["log_a"].to_numpy(float), combo["log_b"].to_numpy(float)
    v, p = combo["v"].to_numpy(float), combo["pred_v"].to_numpy(float)

    mats, lines = [], []
    for (ds, grp), i in combo.groupby(["dataset", "group"], sort=False).indices.items():
        mv, mp = build_matrix(a[i], b[i], v[i]), build_matrix(a[i], b[i], p[i])
        true_any = pred_any = False
        for axis in (0, 1):
            for j in range(mv.shape[axis]):
                lv = mv[j, :] if axis == 0 else mv[:, j]
                lp = mp[j, :] if axis == 0 else mp[:, j]
                ok = ~np.isnan(lv)
                if ok.sum() < 3:
                    continue
                dv, fv = line_steps(lv[ok], delta)
                dp, fp = line_steps(lp[ok], delta)
                true_any |= fv.any()
                pred_any |= fp.any()
                if fv.any():
                    k = np.argmax(np.where(fv, dv, -np.inf))  # largest true rebound step
                    lines.append({
                        "dataset": ds, "group": grp,
                        "true_rise": dv[k], "pred_rise_same_step": dp[k],
                        "pred_flagged_same_step": bool(fp[k]),
                        "pred_flagged_any_step": bool(fp.any()),
                        "pred_rises_same_step": bool(dp[k] > 0),
                    })
        mats.append({"dataset": ds, "group": grp, "true_nonmono": true_any, "pred_nonmono": pred_any})
    return pd.DataFrame(mats), pd.DataFrame(lines)


def summarize(mats, lines):
    t, f = mats[mats.true_nonmono], mats[~mats.true_nonmono]
    return {
        "n_true_nonmono_surfaces": len(t),
        "surface_sensitivity": t.pred_nonmono.mean(),  # true rebound surface -> predicted rebound surface
        "surface_false_positive_rate": f.pred_nonmono.mean(),  # monotone surface -> predicted rebound
        "n_true_rebound_lines": len(lines),
        "line_pred_flagged_same_step": lines.pred_flagged_same_step.mean(),
        "line_pred_flagged_any_step": lines.pred_flagged_any_step.mean(),
        "line_pred_rises_same_step": lines.pred_rises_same_step.mean(),
        "median_true_rise": lines.true_rise.median(),
        "median_pred_rise_same_step": lines.pred_rise_same_step.median(),
        "corr_true_vs_pred_rise": lines[["true_rise", "pred_rise_same_step"]].corr().iloc[0, 1],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, help="Per-fold predictions CSV; may contain '{fold}'.")
    ap.add_argument("--sigma_multiplier", type=float, default=2.0)
    ap.add_argument("--out", default="./out/rebound_in_predictions.csv")
    args = ap.parse_args()

    viab, conc = read_params(VIABILITY_PARAMS), read_params(CONC_PARAMS)
    df = load_data()
    sigma = almanac_replicate_sigma(df, viab)[0]
    delta = max(args.sigma_multiplier * sigma, 0.10)
    print(f"sigma = {sigma:.4f}, delta = {delta:.4f}")

    all_m, all_l = [], []
    for fold, test_df in get_outer_test_sets(df):
        m, l = analyze(attach_predictions(test_df, args.predictions.format(fold=fold)), viab, conc, delta)
        all_m.append(m.assign(fold=fold)), all_l.append(l.assign(fold=fold))
        print(f"fold {fold} done", flush=True)
    m, l = pd.concat(all_m), pd.concat(all_l)

    rows = []
    for name in ["all", "oneil", "almanac"]:
        mm = m if name == "all" else m[m.dataset == name]
        ll = l if name == "all" else l[l.dataset == name]
        rows.append({"subset": name, **summarize(mm, ll)})
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(out.round(3).T.to_string(header=False))
    l.to_csv(args.out.replace(".csv", "_lines.csv"), index=False)


if __name__ == "__main__":
    main()
