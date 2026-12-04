#!/usr/bin/env python3
"""
Double-check the single-head test MSE of each outer fold with three
independent tests, each using that fold's checkpoint (<weight_dir>/fold_k.pth):

  1. fast:          predict_single_head.predict (cached encoders, all eval mode)
  2. train_eval:    the training script's own evaluate() + mainDataset +
                    DataLoader, with every module in eval mode
  3. train_replica: exactly what DeepViability_single_head_train.py does for its
                    final test: model.eval() inside evaluate(), ChemBERTa from
                    from_pretrained (eval mode), and a freshly constructed
                    CellLineAE that is never put in eval mode (dropout active)

Tests 2 and 3 encode every row with ChemBERTa (~170 ms/row on CPU), so all
three tests run on the same random subsample of each test fold (--n_rows).
Test 1 is also run on the full fold. All MSEs are in normalized units, like
the training log.

Usage:
    python verify_test_mse.py --weight_dir ./save/single-head --n_rows 3000
"""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn import MSELoss
from torch.utils.data import DataLoader

import predict_single_head as P
from Dataset import mainDataset
from get_outer_test_sets import get_outer_test_sets, load_data
from DeepViability_single_head_train import evaluate


class _DDPLike:
    """evaluate() calls cellLineEncoder.module.encode, as with a DDP wrapper."""

    def __init__(self, module):
        self.module = module


def mse_stats(pred, true, is_mono):
    err = (np.asarray(pred) - np.asarray(true)) ** 2
    se = err.std(ddof=1) / np.sqrt(len(err))
    return err.mean(), se, err[is_mono].mean(), err[~is_mono].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weight_dir", default="./save/single-head")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--n_rows", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="./out/verify_test_mse.csv")
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.manual_seed(args.seed)
    df = load_data()
    df["conc_col"] = df["conc_col"].fillna(0.0)  # as in the training script
    cell_line_df = pd.read_csv(P.CCLE_DRUGCOMB_FILTERED, index_col=0)
    drug_tokens = torch.load(P.ONEIL_ALMANAC_EMBEDDINGS, map_location=device)
    mse = MSELoss(reduction="mean")
    rows = []

    for fold, test_df in get_outer_test_sets(df):
        if args.folds is not None and fold not in args.folds:
            continue
        sub = test_df.sample(n=min(args.n_rows, len(test_df)), random_state=args.seed)
        mono = sub["is_mono"].to_numpy() == 1
        y = sub["viability"].to_numpy()

        def record(test, n, stats):
            m, se, mm, mc = stats
            rows.append({"fold": fold, "test": test, "n_rows": n, "mse": m, "se": se,
                         "mse_mono": mm, "mse_combo": mc})
            print(f"  fold {fold} | {test:<14} | n={n:<7} | MSE = {m:.6f} (SE {se:.6f}) | "
                  f"mono {mm:.6f} | combo {mc:.6f}", flush=True)

        print(f"Fold {fold}: {len(test_df)} test rows, subsample {len(sub)}", flush=True)

        # Test 1: fast pipeline, on the subsample and on the full fold
        model, chemberta, cell_ae = P.load_fold_models(args.weight_dir, fold, device)
        p_full = P.predict(test_df, model, chemberta, cell_ae, drug_tokens, cell_line_df, device, 4096)
        record("fast_full", len(test_df),
               mse_stats(p_full, test_df["viability"].to_numpy(), test_df["is_mono"].to_numpy() == 1))
        p_sub = P.predict(sub, model, chemberta, cell_ae, drug_tokens, cell_line_df, device, 4096)
        record("fast", len(sub), mse_stats(p_sub, y, mono))

        # Test 2: training-script evaluate(), all modules in eval mode
        loader = DataLoader(mainDataset(sub, cell_line_df), batch_size=16, shuffle=False)
        model.eval(), chemberta.eval(), cell_ae.eval()
        task_mse, point_mse = evaluate(model, drug_tokens, chemberta, _DDPLike(cell_ae),
                                       loader, mse, device)
        record("train_eval", len(sub), (point_mse, np.nan, task_mse[0], task_mse[1]))

        # Test 3: replica of the training script's final test (cell AE left in train mode)
        model, chemberta, cell_ae = P.load_fold_models(args.weight_dir, fold, device)
        cell_ae.train()
        task_mse, point_mse = evaluate(model, drug_tokens, chemberta, _DDPLike(cell_ae),
                                       loader, mse, device)
        record("train_replica", len(sub), (point_mse, np.nan, task_mse[0], task_mse[1]))

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
