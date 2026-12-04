#!/usr/bin/env python3

import torch
import os
import numpy as np
import pandas as pd
import torch.nn as nn
from torch import profiler
from utils.tools import CategoricalCrossEntropyLoss, EarlyStopping, GradNormController
from torch.nn import MSELoss
from sklearn.model_selection import KFold, train_test_split, StratifiedGroupKFold
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    pipeline,
    RobertaModel,
    RobertaTokenizer,
)
import argparse

from static.constant import (
    CellAE_SaveBase,
    CellAE_OutputDim,
    DeepViability_InputDim,
    DeepViability_SaveBase,
    DeepViability_Result,
)
from Models import DeepViability, CellLineAE
from Dataset import mainDataset
import argparse
from transformers import AutoModel
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler


CCLE_DRUGCOMB_FILTERED = "./data/CCLE_DrugComb_filtered.csv"
ONEIL_ALMANAC_CCLE_FILTERED_NORMALIZED_GROUPED = './data/oneil_almanac_ccle_filtered_normalized_grouped.csv'
ONEIL_ALMANAC_EMBEDDINGS = "./data/oneil_almanac_embeddings.pt"
NUM_TASKS = 2
CONC_ZERO = -4.028792219156242

hyper_parameters_candidate = [
    {"learning_rate": 0.0001, "hidden_neurons": [4096, 2048, 1024, 1024]},
]
lambdas = [0, 0.01, 0.1, 1]

patience = 3
epochs = 40
batch_size = 16


def cleanup_ddp():
    dist.destroy_process_group()

def mean_pooling(last_hidden_state, attention_mask):
    # Expand mask to (batch_size, seq_len, 1)
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())
    # Sum of embeddings for non-masked tokens
    sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, dim=1)
    # Count of non-masked tokens
    sum_mask = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)
    # Mean pooling
    return sum_embeddings / sum_mask

# ema_mean_yhat = torch.zeros(1, device=device)
# ema_mean_y = torch.zeros(1, device=device)
# ema_var_yhat = torch.ones(1, device=device)
# ema_var_y = torch.ones(1, device=device)
# momentum = 0.99

# def corr_loss(y_hat, y, eps=1e-6):
#     ema_mean_yhat = momentum * ema_mean_yhat + (1 - momentum) * y_hat.mean()
#     ema_mean_y = momentum * ema_mean_y + (1 - momentum) * y.mean()
#     ema_var_yhat = momentum * ema_var_yhat + (1 - momentum) * y_hat.var(
#         unbiased=False
#     )
#     ema_var_y = momentum * ema_var_y + (1 - momentum) * y.var(unbiased=False)

#     y_hat_c = y_hat - ema_mean_yhat
#     y_c = y - ema_mean_y
#     num = (y_hat_c * y_c).mean()
#     denom = (ema_var_yhat * ema_var_y).sqrt() + eps
#     rho = num / denom
#     return (1 - rho)[0]


def train(
    model,
    drug_embeddings,
    chemBERTa_model,
    cellLineEncoder,
    train_loader,
    optimizer,
    mse,
    device,
    bc_lambda,
):
    model.train()
    chemBERTa_model.train()
    cellLineEncoder.train()
    total_loss_epoch = np.zeros(NUM_TASKS)
    for batch in train_loader:
        (d_row, conc_row, d_col, conc_col, c_exp, is_mono), (viability) = batch

        c_exp = c_exp.to(device).float()
        viability = viability.to(device).float()

        input_ids_row_list, attn_mask_row_list, token_type_ids_row_list = [], [], []
        input_ids_col_list, attn_mask_col_list, token_type_ids_col_list = [], [], []
        conc_row_fixed = []
        conc_col_fixed = []
        mono_mask = []
        for drug_row, c_r, drug_col, c_c, i_m in zip(d_row, conc_row, d_col, conc_col, is_mono):
            # Process drug_row
            row_embedding = drug_embeddings[drug_row]
            input_ids_row_list.append(row_embedding["input_ids"].squeeze(0))
            attn_mask_row_list.append(row_embedding["attention_mask"].squeeze(0))
            token_type_ids_row_list.append(torch.zeros_like(row_embedding["input_ids"].squeeze(0)))

            # Process drug_col, with fallback to drug_row if NaN
            if i_m.item() == 1:
                # Monotherapy: same drug
                col_embedding = row_embedding
                c_c = CONC_ZERO
                mono_mask.append(True)
            else:
                col_embedding = drug_embeddings[drug_col]
                mono_mask.append(False)
            input_ids_col_list.append(col_embedding["input_ids"].squeeze(0))
            attn_mask_col_list.append(col_embedding["attention_mask"].squeeze(0))
            token_type_ids_col_list.append(torch.zeros_like(col_embedding["input_ids"].squeeze(0)))
            conc_row_fixed.append(c_r)
            conc_col_fixed.append(c_c)

        input_ids_row = torch.stack(input_ids_row_list).to(device)
        attn_mask_row = torch.stack(attn_mask_row_list).to(device)
        input_ids_col = torch.stack(input_ids_col_list).to(device)
        attn_mask_col = torch.stack(attn_mask_col_list).to(device)
        token_type_ids_row = torch.stack(token_type_ids_row_list).to(device)
        token_type_ids_col = torch.stack(token_type_ids_col_list).to(device)
        conc_row = torch.tensor(conc_row_fixed, dtype=torch.float32, device=device).unsqueeze(1)
        conc_col = torch.tensor(conc_col_fixed, dtype=torch.float32, device=device).unsqueeze(1)
        mono_mask = torch.tensor(mono_mask, dtype=torch.bool, device=device)



        
        optimizer.zero_grad()

        # Feed into ChemBERTa
        d_row_embeddings = chemBERTa_model(
            input_ids=input_ids_row, attention_mask=attn_mask_row, token_type_ids=token_type_ids_row
        ).last_hidden_state[:, 0, :]
        d_col_embeddings = chemBERTa_model(
            input_ids=input_ids_col, attention_mask=attn_mask_col, token_type_ids=token_type_ids_col
        ).last_hidden_state[:, 0, :]
        c_embeddings = cellLineEncoder.module.encode(c_exp)

        pred_mono, pred_combo, log_vars = model(d_row_embeddings, conc_row, d_col_embeddings, conc_col, c_embeddings)
        
        weighted_losses = []

        if mono_mask.any():
            mono_loss = mse(
                pred_mono[mono_mask],
                viability[mono_mask]
            )
            weighted_losses.append(
                torch.exp(-log_vars[0]) * mono_loss
                + 0.5 * log_vars[0]
            )

        if (~mono_mask).any():
            combo_loss = mse(
                pred_combo[~mono_mask],
                viability[~mono_mask]
            )
            weighted_losses.append(
                torch.exp(-log_vars[1]) * combo_loss
                + 0.5 * log_vars[1]
            )

        supervised_loss = torch.stack(weighted_losses).sum()

        # Boundary-consistency
        if mono_mask.any():
            BC_loss = mse(pred_combo[mono_mask], pred_mono[mono_mask])
        else:
            BC_loss = torch.zeros((), device=device)

        # Final loss
        total_loss = supervised_loss + bc_lambda * BC_loss

        total_loss.backward()
        optimizer.step()

        if mono_mask.any():
            total_loss_epoch[0] += mono_loss.item()
        if (~mono_mask).any():
            total_loss_epoch[1] += combo_loss.item()
        #prof.step()
    if device == torch.device("cuda:0"):
        weights = torch.exp(-log_vars.detach())
        print(f"Per Task Precisions: {', '.join([f'{w:.5f}' for w in weights.cpu().numpy()])}")

    #prof.stop()

    return total_loss_epoch / len(train_loader)


def evaluate(
    model,
    drug_embeddings,
    chemBERTa_model,
    cellLineEncoder,
    val_loader,
    mse,
    device,
    bc_lambda,
):
    model.eval()

    # Exact pointwise statistics for early stopping / reporting.  These are
    # accumulated as SSE + counts instead of averages of minibatch means.
    mono_sse = torch.zeros((), dtype=torch.float64, device=device)
    mono_count = torch.zeros((), dtype=torch.float64, device=device)
    combo_sse = torch.zeros((), dtype=torch.float64, device=device)
    combo_count = torch.zeros((), dtype=torch.float64, device=device)

    # Keep the uncertainty-weighted objective for diagnostics only.
    weighted_loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    batch_count = torch.zeros((), dtype=torch.float64, device=device)

    with torch.no_grad():
        for batch in val_loader:
            (d_row, conc_row, d_col, conc_col, c_exp, is_mono), viability = batch

            c_exp = c_exp.to(device).float()
            viability = viability.to(device).float()

            input_ids_row_list, attn_mask_row_list = [], []
            input_ids_col_list, attn_mask_col_list = [], []
            token_type_ids_row_list = []
            token_type_ids_col_list = []
            conc_row_fixed = []
            conc_col_fixed = []
            mono_mask = []

            for drug_row, c_r, drug_col, c_c, i_m in zip(
                d_row, conc_row, d_col, conc_col, is_mono
            ):
                row_embedding = drug_embeddings[drug_row]
                input_ids_row_list.append(row_embedding["input_ids"].squeeze(0))
                attn_mask_row_list.append(row_embedding["attention_mask"].squeeze(0))
                token_type_ids_row_list.append(
                    torch.zeros_like(row_embedding["input_ids"].squeeze(0))
                )

                if i_m.item() == 1:
                    col_embedding = row_embedding
                    c_c = CONC_ZERO
                    mono_mask.append(True)
                else:
                    col_embedding = drug_embeddings[drug_col]
                    mono_mask.append(False)

                input_ids_col_list.append(col_embedding["input_ids"].squeeze(0))
                attn_mask_col_list.append(col_embedding["attention_mask"].squeeze(0))
                token_type_ids_col_list.append(
                    torch.zeros_like(col_embedding["input_ids"].squeeze(0))
                )
                conc_row_fixed.append(c_r)
                conc_col_fixed.append(c_c)

            input_ids_row = torch.stack(input_ids_row_list).to(device)
            attn_mask_row = torch.stack(attn_mask_row_list).to(device)
            input_ids_col = torch.stack(input_ids_col_list).to(device)
            attn_mask_col = torch.stack(attn_mask_col_list).to(device)
            token_type_ids_row = torch.stack(token_type_ids_row_list).to(device)
            token_type_ids_col = torch.stack(token_type_ids_col_list).to(device)
            conc_row = torch.tensor(
                conc_row_fixed, dtype=torch.float32, device=device
            ).unsqueeze(1)
            conc_col = torch.tensor(
                conc_col_fixed, dtype=torch.float32, device=device
            ).unsqueeze(1)
            mono_mask = torch.tensor(mono_mask, dtype=torch.bool, device=device)

            d_row_embeddings = chemBERTa_model(
                input_ids=input_ids_row,
                attention_mask=attn_mask_row,
                token_type_ids=token_type_ids_row,
            ).last_hidden_state[:, 0, :]
            d_col_embeddings = chemBERTa_model(
                input_ids=input_ids_col,
                attention_mask=attn_mask_col,
                token_type_ids=token_type_ids_col,
            ).last_hidden_state[:, 0, :]

            c_embeddings = cellLineEncoder.module.encode(c_exp)
            pred_mono, pred_combo, log_vars = model(
                d_row_embeddings,
                conc_row,
                d_col_embeddings,
                conc_col,
                c_embeddings,
            )

            weighted_losses = []

            if mono_mask.any():
                mono_errors = pred_mono[mono_mask] - viability[mono_mask]
                mono_loss = torch.mean(mono_errors ** 2)
                mono_sse += torch.sum(mono_errors.double() ** 2)
                mono_count += mono_mask.sum().double()
                weighted_losses.append(
                    torch.exp(-log_vars[0]) * mono_loss + 0.5 * log_vars[0]
                )

            combo_mask = ~mono_mask
            if combo_mask.any():
                combo_errors = pred_combo[combo_mask] - viability[combo_mask]
                combo_loss = torch.mean(combo_errors ** 2)
                combo_sse += torch.sum(combo_errors.double() ** 2)
                combo_count += combo_mask.sum().double()
                weighted_losses.append(
                    torch.exp(-log_vars[1]) * combo_loss + 0.5 * log_vars[1]
                )

            supervised_loss = torch.stack(weighted_losses).sum()

            if mono_mask.any():
                BC_loss = mse(pred_combo[mono_mask], pred_mono[mono_mask])
            else:
                BC_loss = torch.zeros((), device=device)

            weighted_loss_sum += (supervised_loss + bc_lambda * BC_loss).double()
            batch_count += 1.0

    # Combine validation statistics from every DDP rank.  Early stopping is
    # therefore based on one global, sample-weighted pointwise MSE and is
    # independent of the learned uncertainty weights.
    stats = torch.stack(
        [
            mono_sse,
            mono_count,
            combo_sse,
            combo_count,
            weighted_loss_sum,
            batch_count,
        ]
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    global_mono_sse, global_mono_count = stats[0], stats[1]
    global_combo_sse, global_combo_count = stats[2], stats[3]

    mono_mse = (
        global_mono_sse / global_mono_count
        if global_mono_count.item() > 0
        else torch.tensor(float("nan"), dtype=torch.float64, device=device)
    )
    combo_mse = (
        global_combo_sse / global_combo_count
        if global_combo_count.item() > 0
        else torch.tensor(float("nan"), dtype=torch.float64, device=device)
    )

    total_count = global_mono_count + global_combo_count
    prediction_mse = (global_mono_sse + global_combo_sse) / total_count
    weighted_loss_mean = stats[4] / stats[5]

    task_mse = np.array([mono_mse.item(), combo_mse.item()])
    return task_mse, weighted_loss_mean.item(), prediction_mse.item()



def main():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    is_main = (rank == 0)
    if is_main:
        print("CUDA available:", torch.cuda.is_available())
        print("Device count:", torch.cuda.device_count())
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    
    def ddp_reduce_mean(x: float) -> float:
        t = torch.tensor([x], dtype=torch.float32, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return (t / world_size).item()

    parser = argparse.ArgumentParser(
    description="Train DeepViability model with nested cross-validation."
    )
    parser.add_argument(
        "--weight_dir", type=str, required=True, help="Directory to save model weights."
    )
    parser.add_argument(
        "--data_frac", type=float, default=0.1,
        help="Fraction of dose-response groups to keep (stratified by is_mono). 1.0 = full dataset.",
    )
    args = parser.parse_args()

    if is_main:
        print(f"Running on rank {rank} with world size {world_size}")
    
    
    results_per_lambda = {}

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
    drugcomb_df['conc_col'].fillna(0.0, inplace=True)

    # Subsample whole dose-response groups (not rows), stratified by is_mono,
    # with a fixed seed so every rank and every lambda sees the same subset.
    if args.data_frac < 1.0:
        n_before = len(drugcomb_df)
        group_df = drugcomb_df[['group', 'is_mono']].drop_duplicates('group')
        kept_groups = group_df.groupby('is_mono', group_keys=False).sample(
            frac=args.data_frac, random_state=42
        )['group']
        drugcomb_df = drugcomb_df[drugcomb_df['group'].isin(kept_groups)].reset_index(drop=True)
        if is_main:
            print(
                f"Subsampled {args.data_frac:.0%} of groups: {n_before} -> {len(drugcomb_df)} rows",
                flush=True,
            )

    sgkf_outer = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    sgkf_inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    cell_line_df = pd.read_csv(CCLE_DRUGCOMB_FILTERED, index_col=0)
    drug_embeddings = torch.load(ONEIL_ALMANAC_EMBEDDINGS, map_location=device)

    # Load CellLineAE
    cell_path = CellAE_SaveBase + str(CellAE_OutputDim) + ".pth"


    for bc_lambda in lambdas:
        if is_main:
            print(f"========== BC lambda = {bc_lambda} ==========", flush=True)
        DeepViability_SaveBase = f"{args.weight_dir}/lambda_{bc_lambda}/"
        if is_main:
            os.makedirs(DeepViability_SaveBase, exist_ok=True)
        dist.barrier()
        outer_results = []

        for outer_fold, (train_val_idx, test_idx) in enumerate(sgkf_outer.split(drugcomb_df, y=drugcomb_df['is_mono'], groups=drugcomb_df['group'])):
            if is_main:
                print(f"Outer Fold {outer_fold+1}")

            train_val_df = drugcomb_df.iloc[train_val_idx]
            test_df = drugcomb_df.iloc[test_idx]

            hp_i = 0
            result_per_hp = []
            outer_save_path = f"{DeepViability_SaveBase}fold_{outer_fold}.pth"
            # With a single candidate there is nothing to select, so skip the
            # inner CV entirely (it would train 3 models whose results are unused).
            skip_inner_cv = len(hyper_parameters_candidate) == 1
            for hyper_parameters in ([] if skip_inner_cv else hyper_parameters_candidate):
                hidden_neurons = hyper_parameters["hidden_neurons"]
                if is_main:
                    print(
                        "--- Hyper parameters " + str(hp_i) + ":" + str(hyper_parameters) + " ---"
                    )

                inner_results = []
                for inner_fold, (train_idx, val_idx) in enumerate(sgkf_inner.split(train_val_df, y=train_val_df['is_mono'], groups=train_val_df['group'])):
                    inner_save_path = (
                        f"{DeepViability_SaveBase}inner_fold_{outer_fold}_{inner_fold}.pth"
                    )
                    if is_main:
                        print(f"Inner Fold {inner_fold+1}")

                    train_subset = train_val_df.iloc[train_idx].copy()
                    val_subset = train_val_df.iloc[val_idx].copy()
                    mono_train = train_subset[train_subset['is_mono'] == 1]

                    train_dataset = mainDataset(train_subset, cell_line_df)
                    val_dataset = mainDataset(val_subset, cell_line_df)

                    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
                    train_loader = DataLoader(
                        train_dataset, batch_size=batch_size, sampler=train_sampler, pin_memory=True, num_workers=12
                    )
                    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
                    val_loader = DataLoader(
                        val_dataset, batch_size=batch_size, sampler=val_sampler, pin_memory=True, num_workers=12
                    )

                    # Initialization of model, optimizer, and loss functions
                    chemberta_model = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
                    cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
                    cellLineAE.load_state_dict(torch.load(cell_path, map_location=device))
                    for param in cellLineAE.parameters():
                        param.requires_grad = True
                    for param in chemberta_model.parameters():
                        param.requires_grad = True
                    model = DeepViability(hidden_neurons, input_dim=DeepViability_InputDim + 2).to(device)
                    # model = torch.compile(model)
                    # chemberta_model = torch.compile(chemberta_model)
                    # cellLineAE = torch.compile(cellLineAE)
                
                    # Wrap models in DDP
                    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
                    chemberta_model = torch.nn.parallel.DistributedDataParallel(chemberta_model, device_ids=[local_rank], find_unused_parameters=True)
                    cellLineAE = torch.nn.parallel.DistributedDataParallel(cellLineAE, device_ids=[local_rank], find_unused_parameters=True)

                    model_es = EarlyStopping(patience=patience)
                
                    optimizer = AdamW(
                        [
                            {
                                "params": [
                                    p
                                    for n, p in model.named_parameters()
                                    if "drug_cell_line_layer" in n
                                    or "combo_layer" in n
                                    or "mono_layer" in n
                                ],
                                "lr": hyper_parameters["learning_rate"],
                            },
                            {
                                "params": [
                                    p
                                    for n, p in model.named_parameters()
                                    if "combo_out" in n
                                    or "mono_out" in n
                                ],
                                "lr": hyper_parameters["learning_rate"] * 0.3,
                            },
                            {
                                "params": cellLineAE.parameters(),
                                "lr": hyper_parameters["learning_rate"] * 0.1,
                            },
                            {
                                "params": model.module.log_vars,
                                "lr": hyper_parameters["learning_rate"],
                            },
                            {
                                "params": chemberta_model.parameters(),
                                "lr": hyper_parameters["learning_rate"] * 0.1,
                            },
                        ]
                    )

                    mse = MSELoss(reduction="mean").to(device)

                    best_val_loss = float("inf")
                    inner_val_loss = []
                    for epoch in range(epochs):
                        train_sampler.set_epoch(epoch)
                        train_loss = train(
                            model,
                            drug_embeddings,
                            chemberta_model,
                            cellLineAE,
                            train_loader,
                            optimizer,
                            mse,
                            device,
                            bc_lambda,
                        )
                        val_loss_list, weighted_val_loss, val_prediction_mse = evaluate(
                            model,
                            drug_embeddings,
                            chemberta_model,
                            cellLineAE,
                            val_loader,
                            mse,
                            device,
                            bc_lambda,
                        )
                        # Early stopping is based on fixed pointwise validation MSE,
                        # not the learned uncertainty-weighted objective.
                        stop = torch.tensor(0, device=device)
                        if dist.get_rank() == 0:
                            model_es(
                                val_prediction_mse,
                                model,
                                chemberta_model,
                                cellLineAE,
                                inner_save_path
                            )
                            if model_es.early_stop:
                                stop.fill_(1)

                        # --- BROADCAST STOP SIGNAL ---
                        dist.broadcast(stop, src=0)
                        should_break = (stop.item() == 1 or epoch == epochs - 1)
                        if should_break:
                            if dist.get_rank() == 0:
                                best_val_loss = model_es.best_loss
                                inner_results.append(best_val_loss)
                        dist.barrier()
                        if should_break:
                            break
                        if is_main:
                            print(
                                f"\tEpoch {epoch+1}:\n\t\tTrain Loss: {train_loss}\n"
                                f"\t\tVal MSE by task: {val_loss_list}, "
                                f"Weighted Val Loss = {weighted_val_loss:.6f}, "
                                f"Early-Stop MSE = {val_prediction_mse:.6f}",
                                flush=True,
                            )

                dist.barrier()
                if is_main:
                    result_per_inner_fold_mean = np.array(inner_results).mean()
                    result_per_hp.append(result_per_inner_fold_mean)
                    hp_i += 1
                torch.cuda.empty_cache()
            if is_main:
                best_hp_i = 0 if skip_inner_cv else np.array(result_per_hp).argmin()
                best_hp_i_tensor = torch.tensor([best_hp_i], dtype=torch.long, device=device)
            else:
                best_hp_i_tensor = torch.empty(1, dtype=torch.long, device=device)
            dist.broadcast(best_hp_i_tensor, src=0)
            best_hp_i = best_hp_i_tensor.item()
            best_hp = hyper_parameters_candidate[best_hp_i]
            if is_main:
                print("--------- Best parameters: " + str(best_hp) + " ---------")
            sgkf_retrain = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            retrain_train_idx, retrain_val_idx = next(sgkf_retrain.split(
                train_val_df, 
                y=train_val_df['is_mono'], 
                groups=train_val_df['group']
            ))
        
            train_subset = train_val_df.iloc[retrain_train_idx].copy()
            val_subset = train_val_df.iloc[retrain_val_idx].copy()
        
            mono_train = train_subset[train_subset['is_mono'] == 1]

            final_train_dataset = mainDataset(train_subset, cell_line_df)
            final_val_dataset = mainDataset(val_subset, cell_line_df)
            final_test_dataset = mainDataset(test_df, cell_line_df)

            final_train_sampler = DistributedSampler(final_train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            final_val_sampler = DistributedSampler(final_val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            final_test_sampler = DistributedSampler(final_test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            final_train_loader = DataLoader(
                final_train_dataset, batch_size=batch_size, sampler=final_train_sampler, pin_memory=True, num_workers=12
            )
            final_val_loader = DataLoader(
                final_val_dataset, batch_size=batch_size, sampler=final_val_sampler, pin_memory=True, num_workers=12
            )
            final_test_loader = DataLoader(
                final_test_dataset, batch_size=batch_size, sampler=final_test_sampler, pin_memory=True, num_workers=12
            )

            # Retrain model using the best hyperparameters
            chemberta_model = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
            cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
            cellLineAE.load_state_dict(torch.load(cell_path, map_location=device))
            for param in cellLineAE.parameters():
                param.requires_grad = True
            for param in chemberta_model.parameters():
                param.requires_grad = True
            model = DeepViability(best_hp["hidden_neurons"], input_dim=DeepViability_InputDim + 2).to(device)
            model_es = EarlyStopping(patience=patience)
        
            # model = torch.compile(model)
            # chemberta_model = torch.compile(chemberta_model)
            # cellLineAE = torch.compile(cellLineAE)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)
            chemberta_model = torch.nn.parallel.DistributedDataParallel(chemberta_model, device_ids=[local_rank], find_unused_parameters=True)
            cellLineAE = torch.nn.parallel.DistributedDataParallel(cellLineAE, device_ids=[local_rank], find_unused_parameters=True)

            optimizer = AdamW(
                [
                    {
                        "params": [
                            p
                            for n, p in model.named_parameters()
                            if "drug_cell_line_layer" in n
                            or "combo_layer" in n
                            or "mono_layer" in n
                        ],
                        "lr": best_hp["learning_rate"],
                    },
                    {
                        "params": [
                            p
                            for n, p in model.named_parameters()
                            if "combo_out" in n
                            or "mono_out" in n
                        ],
                        "lr": best_hp["learning_rate"] * 0.3,
                    },
                    {
                        "params": cellLineAE.parameters(),
                        "lr": best_hp["learning_rate"] * 0.1,
                    },
                    {
                        "params": model.module.log_vars,
                        "lr": best_hp["learning_rate"],
                    },
                    {
                        "params": chemberta_model.parameters(),
                        "lr": best_hp["learning_rate"] * 0.1,
                    },
                ]
            )
            mse = MSELoss(reduction="mean").to(device)

            for epoch in range(epochs):
                final_train_sampler.set_epoch(epoch)
                train_loss = train(
                    model,
                    drug_embeddings,
                    chemberta_model,
                    cellLineAE,
                    final_train_loader,
                    optimizer,
                    mse,
                    device,
                    bc_lambda,
                )

                val_loss_list, weighted_val_loss, val_prediction_mse = evaluate(
                    model,
                    drug_embeddings,
                    chemberta_model,
                    cellLineAE,
                    final_val_loader,
                    mse,
                    device,
                    bc_lambda,
                )

                # evaluate() already all-reduces pointwise validation statistics
                # across ranks.

                # --- EARLY STOP ONLY ON GLOBAL RANK 0 ---
                stop = torch.tensor(0, device=device)

                if dist.get_rank() == 0:
                    model_es(
                        val_prediction_mse,
                        model,
                        chemberta_model,
                        cellLineAE,
                        outer_save_path
                    )
                    if model_es.early_stop:
                        stop.fill_(1)

                # --- BROADCAST STOP SIGNAL ---
                dist.broadcast(stop, src=0)
                should_break = stop.item() == 1
                dist.barrier()
                if is_main:
                    print(
                        f"\tOuter Retraining Epoch {epoch+1}:\n\t\tTrain Loss: {train_loss}\n"
                        f"\t\tVal MSE by task: {val_loss_list}, "
                        f"Weighted Val Loss = {weighted_val_loss:.6f}, "
                        f"Early-Stop MSE = {val_prediction_mse:.6f}",
                        flush=True,
                    )
                if should_break:
                    break


            # Load the best model
            dist.barrier()
            checkpoint = torch.load(outer_save_path, map_location=device)

            # --- Recreate base models ---
            model = DeepViability(
                best_hp["hidden_neurons"],
                input_dim=DeepViability_InputDim + 2
            ).to(device)

            chemberta_model = AutoModel.from_pretrained(
                "DeepChem/ChemBERTa-77M-MLM",
                attn_implementation="eager"
            ).to(device)

            cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)

            # --- Load weights BEFORE DDP wrapping ---
            model.load_state_dict(checkpoint["model"])
            chemberta_model.load_state_dict(checkpoint["chemberta"])
            cellLineAE.load_state_dict(checkpoint["cellline"])

            # --- Now wrap in DDP ---
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                find_unused_parameters=True
            )

            chemberta_model = torch.nn.parallel.DistributedDataParallel(
                chemberta_model,
                device_ids=[local_rank],
                find_unused_parameters=True
            )

            cellLineAE = torch.nn.parallel.DistributedDataParallel(
                cellLineAE,
                device_ids=[local_rank],
                find_unused_parameters=True
            )
            # Evaluate on the test set
            test_loss_list, weighted_test_loss, test_prediction_mse = evaluate(
                model,
                drug_embeddings,
                chemberta_model,
                cellLineAE,
                final_test_loader,
                mse,
                device,
                bc_lambda,
            )
            if is_main:
                print(
                    f"\tEpoch {epoch+1}:\n\t\tTest MSE by task: {test_loss_list}, "
                    f"Weighted Test Loss = {weighted_test_loss:.6f}, "
                    f"Pointwise Test MSE = {test_prediction_mse:.6f}",
                    flush=True,
                )
                outer_results.append(test_prediction_mse)
            torch.cuda.empty_cache()

        if is_main:
            results_per_lambda[bc_lambda] = outer_results
            print(
                f"BC lambda = {bc_lambda}: Pointwise Test MSE per outer fold = {outer_results}, "
                f"mean = {np.mean(outer_results):.6f} ± {np.std(outer_results, ddof=1):.6f} (SD)",
                flush=True,
            )

    # Compute final test performance
    if is_main:
        print("========== BC lambda ablation summary ==========")
        for bc_lambda, scores in results_per_lambda.items():
            print(
                f"lambda = {bc_lambda}: Nested CV Pointwise Test MSE = "
                f"{np.mean(scores):.6f} ± {np.std(scores, ddof=1):.6f} (SD over {len(scores)} folds)"
            )
    cleanup_ddp()


if __name__ == "__main__":
    main()
    
