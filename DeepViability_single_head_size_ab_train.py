#!/usr/bin/env python3

# Network-size ablation of the single-head model (DeepViability).
#
# Each width in SIZE_CANDIDATES is trained with an otherwise fixed configuration
# on the same 3 outer folds of a group-level subsample (default 20%), and its
# pointwise test MSE is reported. There is no inner CV: every size is evaluated,
# none is selected, so an inner loop would have nothing to choose between.
#
# train(), evaluate() and the training constants (epochs, patience, batch size)
# are imported from DeepViability_single_head_train.py, so the procedure matches
# the single-head run exactly; only the hidden widths change.

import argparse
import csv
import os

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from sklearn.model_selection import StratifiedGroupKFold
from torch.nn import MSELoss
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModel

from Dataset import mainDataset
from Models import CellLineAE, DeepViabilitySingleHead
from static.constant import CellAE_OutputDim, CellAE_SaveBase, DeepViability_InputDim
from utils.tools import EarlyStopping, set_seed
from DeepViability_single_head_train import (
    DeepViability_SaveBase,
    CCLE_DRUGCOMB_FILTERED,
    ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED,
    ONEIL_ALMANAC_EMBEDDINGS,
    batch_size,
    epochs,
    evaluate,
    patience,
    train,
)

LEARNING_RATE = 1e-4
SEED = 42

# Width-scaled variants of the base model. Depth is fixed by DeepViability, and
# its 128-unit bottleneck before the output is hard-coded, so only these four
# widths change. "base" is re-run so it is compared on the same data subset.
SIZE_CANDIDATES = {
    "s": [2048, 1024, 512, 512],  # 0.5x
    "base": [4096, 2048, 1024, 1024],  # 1x
    "l": [8192, 4096, 2048, 2048],  # 2x
}

RESULT_FIELDS = [
    "job_id",
    "data_frac",
    "size",
    "hidden_neurons",
    "head_params",
    "fold",
    "epochs_trained",
    "best_val_mse",
    "test_mono_mse",
    "test_combo_mse",
    "test_mse",
]


def subsample_groups(df, frac, seed):
    """Keep `frac` of the dose-response groups (whole groups, stratified by is_mono)."""
    group_df = df[["group", "is_mono"]].drop_duplicates("group")
    kept = group_df.groupby("is_mono", group_keys=False).sample(frac=frac, random_state=seed)["group"]
    return df[df["group"].isin(kept)].reset_index(drop=True)


def make_splits(df):
    """Outer 3-fold test split, then a 1/5 group split of train_val for early stopping.

    Identical to the outer loop + retrain split of the single-head script.
    """
    outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    retrain = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = []
    for train_val_idx, test_idx in outer.split(df, y=df["is_mono"], groups=df["group"]):
        train_val_df = df.iloc[train_val_idx]
        train_idx, val_idx = next(
            retrain.split(train_val_df, y=train_val_df["is_mono"], groups=train_val_df["group"])
        )
        splits.append((train_val_df.iloc[train_idx], train_val_df.iloc[val_idx], df.iloc[test_idx]))
    return splits


def append_result(path, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Network-size ablation of the single-head DeepViability model (outer CV only)."
    )
    parser.add_argument("--weight_dir", type=str, required=True, help="Directory to save model weights.")
    parser.add_argument(
        "--data_frac", type=float, default=0.2,
        help="Fraction of dose-response groups to keep (stratified by is_mono). 1.0 = full dataset.",
    )
    parser.add_argument(
        "--sizes", nargs="+", choices=list(SIZE_CANDIDATES), default=list(SIZE_CANDIDATES),
        help="Subset of sizes to run, e.g. to split the ablation across jobs.",
    )
    parser.add_argument(
        "--results_csv", type=str, default="result/size_ablation_results.csv",
        help="Per-fold results are appended here as each fold finishes.",
    )
    parser.add_argument("--num_workers", type=int, default=12)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    is_main = rank == 0

    use_cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world_size)
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    def wrap(module):
        return DDP(module, device_ids=[local_rank] if use_cuda else None, find_unused_parameters=True)

    def make_loader(df, shuffle):
        dataset = mainDataset(df, cell_line_df)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=shuffle)
        loader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler, pin_memory=use_cuda, num_workers=args.num_workers
        )
        return loader, sampler

    if is_main:
        print(f"Running on {world_size} rank(s), device type {device.type}", flush=True)
        print(f"Sizes: {', '.join(f'{s}={SIZE_CANDIDATES[s]}' for s in args.sizes)}", flush=True)

    drugcomb_df = pd.read_csv(
        ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED,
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
    drugcomb_df["conc_col"] = drugcomb_df["conc_col"].fillna(0.0)

    if args.data_frac < 1.0:
        n_before = len(drugcomb_df)
        drugcomb_df = subsample_groups(drugcomb_df, args.data_frac, seed=42)
        if is_main:
            print(
                f"Subsampled {args.data_frac:.0%} of groups: {n_before} -> {len(drugcomb_df)} rows",
                flush=True,
            )

    splits = make_splits(drugcomb_df)
    cell_line_df = pd.read_csv(CCLE_DRUGCOMB_FILTERED, index_col=0)
    drug_embeddings = torch.load(ONEIL_ALMANAC_EMBEDDINGS, map_location=device)
    cell_path = CellAE_SaveBase + str(CellAE_OutputDim) + ".pth"
    mse = MSELoss(reduction="mean").to(device)
    job_id = os.environ.get("SLURM_JOB_ID", "local")

    if is_main:
        os.makedirs(os.path.dirname(args.results_csv) or ".", exist_ok=True)

    results = {}
    for size_name in args.sizes:
        hidden_neurons = SIZE_CANDIDATES[size_name]
        save_dir = os.path.join(args.weight_dir, f"size_{size_name}")
        if is_main:
            os.makedirs(save_dir, exist_ok=True)
            print(f"========== Size {size_name}: hidden_neurons = {hidden_neurons} ==========", flush=True)
        dist.barrier()
        results[size_name] = []

        for fold, (train_df, val_df, test_df) in enumerate(splits):
            train_loader, train_sampler = make_loader(train_df, shuffle=True)
            val_loader, _ = make_loader(val_df, shuffle=False)
            test_loader, _ = make_loader(test_df, shuffle=False)
            save_path = os.path.join(save_dir, f"fold_{fold}.pth")

            # Same seed for every size, so sizes differ only in width. DDP copies
            # rank 0's init to all ranks; the rank offset only decorrelates dropout.
            set_seed(SEED + rank)
            chemberta_model = AutoModel.from_pretrained(
                "DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager"
            ).to(device)
            cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
            cellLineAE.load_state_dict(torch.load(cell_path, map_location=device))
            model = DeepViabilitySingleHead(hidden_neurons, input_dim=DeepViability_InputDim + 2).to(device)
            head_params = sum(p.numel() for p in model.parameters())

            model = wrap(model)
            chemberta_model = wrap(chemberta_model)
            cellLineAE = wrap(cellLineAE)

            optimizer = AdamW(
                [
                    {
                        "params": [
                            p
                            for n, p in model.named_parameters()
                            if "drug_cell_line_layer" in n or "mono_combo_layer" in n
                        ],
                        "lr": LEARNING_RATE,
                    },
                    {
                        "params": [p for n, p in model.named_parameters() if "mono_combo_out" in n],
                        "lr": LEARNING_RATE * 0.3,
                    },
                    {"params": cellLineAE.parameters(), "lr": LEARNING_RATE * 0.1},
                    {"params": chemberta_model.parameters(), "lr": LEARNING_RATE * 0.1},
                ]
            )
            model_es = EarlyStopping(patience=patience)

            if is_main:
                print(
                    f"--- Size {size_name}, outer fold {fold + 1}/{len(splits)}: "
                    f"{head_params:,} head params; "
                    f"train/val/test rows = {len(train_df)}/{len(val_df)}/{len(test_df)} ---",
                    flush=True,
                )

            epochs_trained = 0
            for epoch in range(epochs):
                train_sampler.set_epoch(epoch)
                train_loss = train(
                    model, drug_embeddings, chemberta_model, cellLineAE, train_loader, optimizer, mse, device
                )
                val_task_mse, val_mse = evaluate(
                    model, drug_embeddings, chemberta_model, cellLineAE, val_loader, mse, device
                )
                epochs_trained = epoch + 1

                stop = torch.tensor(0, device=device)
                if is_main:
                    print(
                        f"\tEpoch {epoch + 1}:\n\t\tTrain Loss: {train_loss}\n"
                        f"\t\tVal MSE by task: {val_task_mse}, Early-Stop MSE = {val_mse:.6f}",
                        flush=True,
                    )
                    model_es(val_mse, model, chemberta_model, cellLineAE, save_path)
                    if model_es.early_stop:
                        stop.fill_(1)
                dist.broadcast(stop, src=0)
                if stop.item() == 1:
                    break

            # Rank 0 wrote the best checkpoint; every rank evaluates it on the test fold.
            dist.barrier()
            checkpoint = torch.load(save_path, map_location=device)
            model.module.load_state_dict(checkpoint["model"])
            chemberta_model.module.load_state_dict(checkpoint["chemberta"])
            cellLineAE.module.load_state_dict(checkpoint["cellline"])

            test_task_mse, test_mse = evaluate(
                model, drug_embeddings, chemberta_model, cellLineAE, test_loader, mse, device
            )
            if is_main:
                print(
                    f"\t[{size_name}] fold {fold + 1} test MSE by task: {test_task_mse}, "
                    f"Pointwise Test MSE = {test_mse:.6f}",
                    flush=True,
                )
                results[size_name].append(test_mse)
                append_result(
                    args.results_csv,
                    {
                        "job_id": job_id,
                        "data_frac": args.data_frac,
                        "size": size_name,
                        "hidden_neurons": "-".join(map(str, hidden_neurons)),
                        "head_params": head_params,
                        "fold": fold,
                        "epochs_trained": epochs_trained,
                        "best_val_mse": checkpoint["best_loss"],
                        "test_mono_mse": test_task_mse[0],
                        "test_combo_mse": test_task_mse[1],
                        "test_mse": test_mse,
                    },
                )

            del model, chemberta_model, cellLineAE, optimizer, checkpoint
            if use_cuda:
                torch.cuda.empty_cache()

        if is_main:
            scores = results[size_name]
            print(
                f"Size {size_name}: Pointwise Test MSE per outer fold = {scores}, "
                f"mean = {np.mean(scores):.6f} ± {np.std(scores, ddof=1):.6f} (SD)",
                flush=True,
            )

    if is_main:
        print("========== Network-size ablation summary ==========")
        for size_name, scores in results.items():
            print(
                f"{size_name:>4} {str(SIZE_CANDIDATES[size_name]):<26}: Pointwise Test MSE = "
                f"{np.mean(scores):.6f} ± {np.std(scores, ddof=1):.6f} (SD over {len(scores)} folds)"
            )
        print(f"Per-fold results appended to {args.results_csv}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
