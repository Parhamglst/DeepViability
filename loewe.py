import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import curve_fit, brentq
from Summarize_viability_logs import MEAN_STDS, CONC_MEAN_STDS

TEST_SET_0 = "./data/oneil_almanac_test_set_0_loewe.csv"
SCALING_FACTOR = 100.0

COLUMNS = [
    'batch_id',
    'cell_line_name',
    'drug_row',
    'drug_col',
    'conc_row',
    'conc_col',
    'viability',
]


def normalize_concentrations(df):
    """Convert NaN concentrations to 0 (single canonical mono encoding)."""
    df = df.copy()
    df['conc_row'] = df['conc_row'].fillna(0.0)
    df['conc_col'] = df['conc_col'].fillna(0.0)
    return df


def generate_batch_id(df):
    df = df.copy()
    df['batch_id'] = (
        df['drug_row'].astype(str) + '_' +
        df['drug_col'].astype(str) + '_' +
        df['cell_line_name'].astype(str)
    )
    return df


def isolate_combos(df):
    return df[(df['conc_row'] > 0) & (df['conc_col'] > 0)]


def isolate_monos(df):
    return df[
        ((df['conc_row'] > 0) & (df['conc_col'] == 0)) |
        ((df['conc_row'] == 0) & (df['conc_col'] > 0))
    ]

def mono_dict_from_df(mono_df):
    """
    Key: (drug, cell_line)
    Value: list of (conc, viability)
    """
    mono_dict = {}

    # Inside mono_dict_from_df
    mono_df = mono_df.groupby(['drug_row', 'cell_line_name', 'conc_row'])[['viability', 'predicted_viability']].mean().reset_index()
    for _, row in mono_df.iterrows():
        if row['conc_row'] > 0:
            drug = row['drug_row']
            conc = row['conc_row']
        else:
            drug = row['drug_col']
            conc = row['conc_col']

        key = (drug, row['cell_line_name'])
        mono_dict.setdefault(key, []).append((conc, row['viability'], row['predicted_viability']))

    return mono_dict


def fill_dose_response_matrices(combo_chunk, mono_dict):
    batch_results = []

    for batch_id, batch_data in combo_chunk.groupby('batch_id'):
        sample = batch_data.iloc[0]

        drug_a = sample['drug_row']
        drug_b = sample['drug_col']
        cell_line = sample['cell_line_name']

        mono_a = mono_dict.get((drug_a, cell_line), [])
        mono_b = mono_dict.get((drug_b, cell_line), [])

        mono_a_rows = pd.DataFrame(mono_a, columns=['conc_row', 'viability', 'predicted_viability'])
        mono_a_rows['conc_col'] = 0.0

        mono_b_rows = pd.DataFrame(mono_b, columns=['conc_col', 'viability', 'predicted_viability'])
        mono_b_rows['conc_row'] = 0.0

        mono_rows = pd.concat([mono_a_rows, mono_b_rows], ignore_index=True)

        mono_rows['drug_row'] = drug_a
        mono_rows['drug_col'] = drug_b
        mono_rows['cell_line_name'] = cell_line
        mono_rows['batch_id'] = batch_id

        full_matrix = pd.concat(
            [mono_rows, batch_data],
            ignore_index=True
        )

        batch_results.append(full_matrix)

    return pd.concat(batch_results, ignore_index=True)


def multithread_process_loewe_data(file_path, full_df, num_workers=8):
    df = pd.read_csv(
        file_path,
        dtype={
            "drug_row": str,
            "drug_col": str,
            "cell_line_name": str,
            "conc_row": float,
            "conc_col": float,
            "viability": float,
        },
    )

    df = normalize_concentrations(df)
    df = generate_batch_id(df)

    full_df = normalize_concentrations(full_df)
    full_df = generate_batch_id(full_df)

    combo_df = isolate_combos(df)
    mono_df = isolate_monos(full_df)

    mono_dict = mono_dict_from_df(mono_df)

    batches = combo_df['batch_id'].unique()
    splits = np.array_split(batches, num_workers)

    chunks = [
        combo_df[combo_df['batch_id'].isin(split)]
        for split in splits if len(split) > 0
    ]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(
            executor.map(
                fill_dose_response_matrices,
                chunks,
                [mono_dict] * len(chunks)
            )
        )

    out = pd.concat(results, ignore_index=True)
    out = out.sort_values(
        ['batch_id', 'conc_row', 'conc_col']
    ).reset_index(drop=True)

    return out


# ---------------------------------------------
# Loewe Calculation from scratch
# ---------------------------------------------

def hill_4p_log(logd, Emin, Emax, logEC50, h):
    return Emin + (Emax - Emin) / (1.0 + 10 ** ((logd - logEC50) * h))

def fit_hill_curve(conc, effect):
    conc, effect = np.asarray(conc), np.asarray(effect)
    mask = (conc > 0) & np.isfinite(effect)
    conc, logc = conc[mask], np.log10(conc[mask])
    effect = effect[mask]

    if len(conc) < 4: raise RuntimeError("Points < 4")
    
    p0 = [np.min(effect), np.max(effect), np.median(logc), 1.0]
    bounds = ([0, 0, logc.min()-2, 0.1], [1.1, 1.1, logc.max()+2, 10.0])
    
    popt, _ = curve_fit(hill_4p_log, logc, effect, p0=p0, bounds=bounds, maxfev=10000)
    return popt

def invert_hill(y, params):
    Emin, Emax, logEC50, h = params
    # Clip y to avoid log of negative/zero
    y = np.clip(y, Emin + 1e-5, Emax - 1e-5)
    ratio = (Emax - Emin) / (y - Emin) - 1.0
    return 10 ** (logEC50 + np.log10(ratio) / h)

def loewe_root_func(y, d1, d2, params1, params2):
    """The function we want to find the root of: (d1/D1 + d2/D2) - 1 = 0"""
    D1 = invert_hill(y, params1)
    D2 = invert_hill(y, params2)
    return (d1 / D1) + (d2 / D2) - 1.0

def get_expected_loewe_viability(d1, d2, params1, params2):
    """Finds the viability y that satisfies Loewe additivity."""
    # Search range is between the fitted Emin and Emax of the drugs
    low = max(params1[0], params2[0]) + 1e-6
    high = min(params1[1], params2[1]) - 1e-6
    
    try:
        # We find the viability y such that the doses d1, d2 are additive
        return brentq(loewe_root_func, low, high, args=(d1, d2, params1, params2))
    except (ValueError, RuntimeError):
        # Fallback if the root isn't bracketed (e.g. doses are too high/low)
        return np.nan

def calculate_deep_synergy_metrics(df):
    """
    Calculates Synergy Score S = y_expected - y_observed
    Matches the DeepSynergy (Preuer et al.) evaluation style.
    """
    df = df.copy()
    results = []
    
    grouped = df.groupby(['drug_row', 'drug_col', 'cell_line_name'])
    
    for names, block in grouped:
        m1 = block[(block.conc_row > 0) & (block.conc_col == 0)]
        m2 = block[(block.conc_row == 0) & (block.conc_col > 0)]
        
        if len(m1) < 4 or len(m2) < 4: continue
        
        try:
            p1 = fit_hill_curve(m1.conc_row, m1.viability)
            p2 = fit_hill_curve(m2.conc_col, m2.viability)
        except: continue
        
        combos = block[(block.conc_row > 0) & (block.conc_col > 0)].copy()
        
        for idx, row in combos.iterrows():
            y_exp = get_expected_loewe_viability(row.conc_row, row.conc_col, p1, p2)
            if np.isnan(y_exp): continue
            
            low = max(p1[0], p2[0]) + 1e-6
            high = min(p1[1], p2[1]) - 1e-6
            ov = np.clip(row.viability, low, high)
            pv = np.clip(row.predicted_viability, low, high)
            
            # Synergy = Expected_Viability - Observed_Viability
            # (Higher S means the drug was more effective than expected = Synergy)
            s_true = (y_exp - ov) * SCALING_FACTOR
            s_pred = (y_exp - pv) * SCALING_FACTOR
            
            results.append({'true_s': s_true, 'pred_s': s_pred})

    res_df = pd.DataFrame(results)
    mse = np.mean((res_df['true_s'] - res_df['pred_s'])**2)
    pearson = res_df['true_s'].corr(res_df['pred_s'])
    
    print(f"--- DeepSynergy Style Metrics (Scale: {SCALING_FACTOR}) ---")
    print(f"Loewe Synergy MSE: {mse:.4f}")
    print(f"Synergy Pearson r: {pearson:.4f}")
    print(f"Total Combination Points: {len(res_df)}")
    
    return mse

def calculate_loewe(df):
    lt = np.array(df['loewe_true'])
    lp = np.array(df['loewe_pred'])
    tp = []
    for t, p in zip(lt, lp):
        if np.isnan(t) or np.isnan(p) or 1 < abs(t) or 1 < abs(p):
            continue
        tp.append((t, p))
    
    ts = np.array([t for t, p in tp])
    ps = np.array([p for t, p in tp])
    
    print("Loewe MSE:", np.mean((ts - ps) ** 2))
    
def calculate_viability_corr(df):
    df = df[(df['conc_col'] == 0) | (df['conc_row'] == 0)]
    true_vals = df['viability'].values
    pred_vals = df['predicted_viability'].values
    mask = ~np.isnan(true_vals) & ~np.isnan(pred_vals)
    true_vals = true_vals[mask]
    pred_vals = pred_vals[mask]
    corr = np.corrcoef(true_vals, pred_vals)[0, 1]
    print("Viability Pearson Correlation:", corr)

def calculate_viability_mse(df):
    # df = df[(df['conc_col'] == 0) | (df['conc_row'] == 0)]
    true_vals = df['viability'].values
    pred_vals = df['predicted_viability'].values
    mask = ~np.isnan(true_vals) & ~np.isnan(pred_vals)
    true_vals = true_vals[mask]
    pred_vals = pred_vals[mask]
    mse = np.mean((true_vals - pred_vals) ** 2)
    print("Viability MSE:", mse)
    
def unnormalize_values(df):
    df = df.copy()
    df['viability'] = df['viability'] * MEAN_STDS[0][1] + MEAN_STDS[0][0]
    df['predicted_viability'] = df['predicted_viability'] * MEAN_STDS[0][1] + MEAN_STDS[0][0]
    
    df['conc_row'] = df['conc_row'] * CONC_MEAN_STDS['row'][1] + CONC_MEAN_STDS['row'][0]
    df['conc_row'] = 10 ** df['conc_row'] - 1e-12
    df['conc_col'] = df['conc_col'] * CONC_MEAN_STDS['col'][1] + CONC_MEAN_STDS['col'][0]
    df['conc_col'] = 10 ** df['conc_col'] - 1e-12
    df.to_csv('./data/oneil_almanac_ccle_filtered_predictions_unnormalized.csv', index=False)
    return df

if __name__ == "__main__":
    big_df = pd.read_csv(
        "./data/oneil_almanac_ccle_filtered_normalized_grouped.csv",
        dtype={
            "drug_row": str,
            "drug_col": str,
            "cell_line_name": str,
            "conc_row": float,
            "conc_col": float,
            "viability": float,
            "predicted_viability": float,
        },
    )
    # calculate_loewe(big_df)
    # big_df["viability"] = big_df["viability"].clip(0.0, 1.0)
    # big_df["predicted_viability"] = big_df["predicted_viability"].clip(0.0, 1.0)

    # mse = evaluate_loewe_mse(big_df)
    # print(f"Loewe MSE on full dataset: {mse:.6f}")
    loewe_df = pd.read_csv(
        # "./data/oneil_almanac_ccle_filtered_predictions_unnormalized.csv",
        "./data/tidy_second_split.csv",
        dtype={
            "drug_row": str,
            "drug_col": str,
            "cell_line_name": str,
            "conc_row": float,
            "conc_col": float,
            "viability": float,
            "predicted_viability": float,
            "synergy_loewe": float,
            "loewe_pred": float,
        },
    )
    # multithread_process_loewe_data("./data/oneil_almanac_ccle_filtered_predictions_unnormalized.csv", loewe_df).to_csv("./data/tidy_second_split_.csv", index=False)
    # calculate_viability_mse(loewe_df)
    # unnormalize_values(loewe_df)
    # calculate_loewe(loewe_df)
    calculate_deep_synergy_metrics(loewe_df)