#!/usr/bin/env python3
"""
Predict viability on each outer-fold test set with the single-head model
trained by DeepViability_single_head_train.py (DeepViabilitySingleHead, checkpoints
<weight_dir>/fold_{k}.pth).

Inputs are prepared exactly as in training:
  - drugs: tokens from oneil_almanac_embeddings.pt -> ChemBERTa CLS embedding
    (token_type_ids = 0); monotherapy rows use drug_row for both slots and
    conc_col = CONC_ZERO
  - cell lines: raw rows of CCLE_DrugComb_filtered.csv -> CellLineAE encoder
In eval mode the drug and cell-line encodings depend only on the drug / cell
line, so they are computed once per unique drug / cell line and then fed to
the prediction head in batches. This gives the same outputs as encoding every
row separately, but is much faster.

Output: <out_dir>/single_head_fold_{k}_predictions.csv with the test rows,
`orig_index` (row in the full dataset) and `predicted_viability` (normalized
units, like `viability`). It can be passed to get_outer_test_sets.py:
    --predictions "<out_dir>/single_head_fold_{fold}_predictions.csv"

Usage:
    python predict_single_head.py --weight_dir ./save/single-head --out_dir ./out/predictions
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from get_outer_test_sets import load_data, get_outer_test_sets
from Models import DeepViabilitySingleHead, CellLineAE
from static.constant import CellAE_OutputDim, DeepViability_InputDim

CCLE_DRUGCOMB_FILTERED = "./data/CCLE_DrugComb_filtered.csv"
ONEIL_ALMANAC_EMBEDDINGS = "./data/oneil_almanac_embeddings.pt"
CONC_ZERO = -4.028792219156242
HIDDEN_NEURONS = [4096, 2048, 1024, 1024]
CHEMBERTA = "DeepChem/ChemBERTa-77M-MLM"


def load_fold_models(weight_dir, fold, device):
    ckpt = torch.load(os.path.join(weight_dir, f"fold_{fold}.pth"), map_location=device)
    model = DeepViabilitySingleHead(HIDDEN_NEURONS, input_dim=DeepViability_InputDim + 2).to(device)
    chemberta = AutoModel.from_pretrained(CHEMBERTA, attn_implementation="eager").to(device)
    cell_ae = CellLineAE(output_dim=CellAE_OutputDim).to(device)
    model.load_state_dict(ckpt["model"])
    chemberta.load_state_dict(ckpt["chemberta"])
    cell_ae.load_state_dict(ckpt["cellline"])
    return model.eval(), chemberta.eval(), cell_ae.eval()


@torch.no_grad()
def encode_drugs(chemberta, drug_tokens, drugs, device, batch_size):
    out = {}
    for i in range(0, len(drugs), batch_size):
        names = drugs[i:i + batch_size]
        ids = torch.stack([drug_tokens[d]["input_ids"].squeeze(0) for d in names]).to(device)
        mask = torch.stack([drug_tokens[d]["attention_mask"].squeeze(0) for d in names]).to(device)
        cls = chemberta(input_ids=ids, attention_mask=mask,
                        token_type_ids=torch.zeros_like(ids)).last_hidden_state[:, 0, :]
        out.update(zip(names, cls.float().cpu()))
    return out


@torch.no_grad()
def encode_cell_lines(cell_ae, cell_line_df, cells, device, batch_size):
    out = {}
    for i in range(0, len(cells), batch_size):
        names = cells[i:i + batch_size]
        x = torch.tensor(cell_line_df.loc[names].to_numpy(), dtype=torch.float32, device=device)
        out.update(zip(names, cell_ae.encode(x).float().cpu()))
    return out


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

    preds = []
    for i in range(0, len(test_df), batch_size):
        sl = slice(i, i + batch_size)
        out = model(
            drug_mat[r_idx[sl]].to(device), conc_row_t[sl].to(device),
            drug_mat[c_idx[sl]].to(device), conc_col_t[sl].to(device),
            cell_mat[cl_idx[sl]].to(device),
        )
        preds.append(out.float().cpu().numpy().reshape(-1))
    return np.concatenate(preds)


def default_device():
    """CUDA if it is available and this PyTorch build can run kernels on it."""
    if torch.cuda.is_available():
        try:
            (torch.ones(1, device="cuda") + 1).item()
            return "cuda"
        except Exception:
            print("CUDA is present but unusable with this PyTorch build; using CPU.")
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Single-head predictions on the outer test folds.")
    parser.add_argument("--weight_dir", default="./save/single-head")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--device", default=None, help="Default: CUDA if usable, else CPU.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device or default_device())
    df = load_data()
    cell_line_df = pd.read_csv(CCLE_DRUGCOMB_FILTERED, index_col=0)
    drug_tokens = torch.load(ONEIL_ALMANAC_EMBEDDINGS, map_location="cpu")

    for fold, test_df in get_outer_test_sets(df):
        if args.folds is not None and fold not in args.folds:
            continue
        print(f"Fold {fold}: {len(test_df)} test rows", flush=True)
        model, chemberta, cell_ae = load_fold_models(args.weight_dir, fold, device)
        pred = predict(test_df, model, chemberta, cell_ae, drug_tokens, cell_line_df,
                       device, args.batch_size)
        out = test_df.copy()
        out["predicted_viability"] = pred
        err = pred - out["viability"].to_numpy()
        mono = out["is_mono"].to_numpy() == 1
        print(f"  Pointwise test MSE (normalized): all = {np.mean(err ** 2):.6f}, "
              f"mono = {np.mean(err[mono] ** 2):.6f}, combo = {np.mean(err[~mono] ** 2):.6f}")
        path = os.path.join(args.out_dir, f"single_head_fold_{fold}_predictions.csv")
        out.to_csv(path, index_label="orig_index")
        print(f"  -> {path}", flush=True)
        del model, chemberta, cell_ae
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
