#!/usr/bin/env python3
"""
Predict viability on each outer-fold test set with the two-head model trained
by DeepViability_train.py (DeepViability, checkpoints <weight_dir>/fold_{k}.pth),
and report per-dataset RMSE (O'Neil = has BatchID, ALMANAC = no BatchID).

Head routing matches evaluate() in DeepViability_train.py: monotherapy rows are
scored with the mono head, combination rows with the combo head.

RMSE is reported in un-normalized viability units: RMSE_raw = RMSE_norm * std,
with std = 0.2833376605816117 (data/oneil_almanac_params.txt).

Usage:
    python predict_two_head.py --weight_dir ./save/two-head --out_dir ./out/predictions
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from get_outer_test_sets import load_data, get_outer_test_sets, dataset_labels
from predict_single_head import (
    CCLE_DRUGCOMB_FILTERED, ONEIL_ALMANAC_EMBEDDINGS, CONC_ZERO, HIDDEN_NEURONS,
    CHEMBERTA, encode_drugs, encode_cell_lines, default_device,
)
from Models import DeepViability, CellLineAE
from static.constant import CellAE_OutputDim, DeepViability_InputDim

VIABILITY_STD = 0.2833376605816117


def load_fold_models(weight_dir, fold, device):
    ckpt = torch.load(os.path.join(weight_dir, f"fold_{fold}.pth"), map_location=device)
    model = DeepViability(HIDDEN_NEURONS, input_dim=DeepViability_InputDim + 2).to(device)
    chemberta = AutoModel.from_pretrained(CHEMBERTA, attn_implementation="eager").to(device)
    cell_ae = CellLineAE(output_dim=CellAE_OutputDim).to(device)
    model.load_state_dict(ckpt["model"])
    chemberta.load_state_dict(ckpt["chemberta"])
    cell_ae.load_state_dict(ckpt["cellline"])
    return model.eval(), chemberta.eval(), cell_ae.eval()


@torch.no_grad()
def predict(test_df, model, chemberta, cell_ae, drug_tokens, cell_line_df, device, batch_size):
    is_mono = test_df["is_mono"].to_numpy() == 1
    d_row = test_df["drug_row"].astype(str).to_numpy()
    d_col = np.where(is_mono, d_row, test_df["drug_col"].astype(str).to_numpy())
    conc_row = test_df["conc_row"].to_numpy(dtype=np.float32)
    conc_col = np.where(is_mono, CONC_ZERO, test_df["conc_col"].to_numpy()).astype(np.float32)
    cells = test_df["cell_line_name"].to_numpy()

    drugs = sorted(set(d_row) | set(d_col))
    drug_emb = encode_drugs(chemberta, drug_tokens, drugs, device, 64)
    cell_names = sorted(set(cells))
    cell_emb = encode_cell_lines(cell_ae, cell_line_df, cell_names, device, 64)

    drug_mat = torch.stack([drug_emb[d] for d in drugs])
    cell_mat = torch.stack([cell_emb[c] for c in cell_names])
    drug_pos = {d: i for i, d in enumerate(drugs)}
    cell_pos = {c: i for i, c in enumerate(cell_names)}
    r_idx = torch.tensor([drug_pos[d] for d in d_row])
    c_idx = torch.tensor([drug_pos[d] for d in d_col])
    cl_idx = torch.tensor([cell_pos[c] for c in cells])
    conc_row_t = torch.from_numpy(conc_row).unsqueeze(1)
    conc_col_t = torch.from_numpy(conc_col).unsqueeze(1)
    mono_t = torch.from_numpy(is_mono)

    preds = []
    for i in range(0, len(test_df), batch_size):
        sl = slice(i, i + batch_size)
        pred_mono, pred_combo, _ = model(
            drug_mat[r_idx[sl]].to(device), conc_row_t[sl].to(device),
            drug_mat[c_idx[sl]].to(device), conc_col_t[sl].to(device),
            cell_mat[cl_idx[sl]].to(device),
        )
        pred = torch.where(mono_t[sl].to(device), pred_mono, pred_combo)
        preds.append(pred.float().cpu().numpy().reshape(-1))
    return np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser(description="Two-head per-dataset RMSE on the outer test folds.")
    parser.add_argument("--weight_dir", default="./save/two-head")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--device", default=None, help="Default: CUDA if usable, else CPU.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device or default_device())
    df = load_data()
    cell_line_df = pd.read_csv(CCLE_DRUGCOMB_FILTERED, index_col=0)
    drug_tokens = torch.load(ONEIL_ALMANAC_EMBEDDINGS, map_location="cpu")

    rows = []
    for fold, test_df in get_outer_test_sets(df):
        print(f"Fold {fold}: {len(test_df)} test rows", flush=True)
        model, chemberta, cell_ae = load_fold_models(args.weight_dir, fold, device)
        pred = predict(test_df, model, chemberta, cell_ae, drug_tokens, cell_line_df,
                       device, args.batch_size)
        out = test_df.copy()
        out["predicted_viability"] = pred
        path = os.path.join(args.out_dir, f"two_head_fold_{fold}_predictions.csv")
        out.to_csv(path, index_label="orig_index")

        sq_err = (pred - out["viability"].to_numpy()) ** 2
        mono = out["is_mono"].to_numpy() == 1
        ds = dataset_labels(out).to_numpy()
        print(f"  Normalized MSE: all = {sq_err.mean():.6f}, mono = {sq_err[mono].mean():.6f}, "
              f"combo = {sq_err[~mono].mean():.6f}", flush=True)
        for name in ["oneil", "almanac", "all"]:
            sel = np.ones_like(mono) if name == "all" else (ds == name)
            for subset, m in [("all", sel), ("mono", sel & mono), ("combo", sel & ~mono)]:
                rows.append({
                    "fold": fold, "dataset": name, "subset": subset, "n": int(m.sum()),
                    "rmse_raw": float(np.sqrt(sq_err[m].mean()) * VIABILITY_STD),
                })
        del model, chemberta, cell_ae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(args.out_dir, "two_head_rmse_per_fold.csv"), index=False)
    summary = (res.groupby(["dataset", "subset"])["rmse_raw"]
               .agg(mean="mean", sd=lambda x: x.std(ddof=1)).reset_index())
    print("\nPer-fold un-normalized RMSE:")
    print(res.pivot_table(index=["dataset", "subset"], columns="fold", values="rmse_raw").to_string())
    print("\nMean +/- SD (ddof=1) across 3 outer folds, un-normalized RMSE:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
