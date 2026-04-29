import re
import ast
from xml.parsers.expat import model
import numpy as np
from transformers import AutoModel
import pandas as pd
from Models import MTLSynergy3, CellLineAE
import torch
from transformers import RobertaTokenizer
from static.constant import Ver3_CellAE_OutputDim, Ver3_MTLSynergy_InputDim, CellAE_OutputDim, MTLSynergy_InputDim
from collections import OrderedDict
from sklearn.model_selection import KFold, train_test_split, StratifiedGroupKFold
from scipy.stats import pearsonr
from Preprocess_Data import get_smiles_almanac

LABELS = ['viability']
COLORS = ['blue']
# MEAN_STDS= [(67.67636802830089, 44.525290054033725)]
MEAN_STDS = [(0.8093590938007934, 0.2833376605816117)]
CONC_MEAN_STDS = {"row":(-6.684833699284862, 1.4511271191680821), "col":(-6.5907407633068615, 1.3426503384743953)}
WEIGHTS = [[4096, 2048, 1024, 1024], [2048, 1024, 512, 512]]
CCLE_DRUGCOMB_FILTERED = './data/CCLE_DrugComb_filtered.csv'
ALMANAC_NAMES = './data/ALMANAC_names.csv'
CELL_LINES_GENES_FILTERED = './data/CCLE_genes_filtered.csv'
ONEIL_ALMANAC_EMBEDDINGS = './data/oneil_almanac_embeddings.pt'
CONC_ZERO = -4.028792219156242

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def name_to_depmap(name, sample_info_df):
    try:
        return sample_info_df[sample_info_df['stripped_cell_line_name'].str.lower() == name.lower()].iloc[0]['DepMap_ID']
    except:
        raise ValueError('Cell line not found in sample info file')

def prepareCellLine(cellLine):
    cellLine = re.sub(r"[-. ]", "", cellLine)
    global _SAMPLE_INFO_CACHE
    if '_SAMPLE_INFO_CACHE' not in globals() or _SAMPLE_INFO_CACHE is None:
        _SAMPLE_INFO_CACHE = pd.read_csv('./data/sample_info.csv')
    sample_info = _SAMPLE_INFO_CACHE
    depmap_id = name_to_depmap(cellLine, sample_info)
    global _CELL_LINE_FEATURES_CACHE
    if '_CELL_LINE_FEATURES_CACHE' not in globals() or _CELL_LINE_FEATURES_CACHE is None:
        _CELL_LINE_FEATURES_CACHE = pd.read_csv(CELL_LINES_GENES_FILTERED)
        _CELL_LINE_FEATURES_CACHE.set_index('Unnamed: 0', inplace=True)
    cellLineDf = _CELL_LINE_FEATURES_CACHE
    cellLineFeatures = cellLineDf.loc[depmap_id]
    global _CELL_LINE_STATS_CACHE
    if '_CELL_LINE_STATS_CACHE' not in globals() or _CELL_LINE_STATS_CACHE is None:
        _CELL_LINE_STATS_CACHE = pd.read_json("./data/cell_line_params.json")
        _CELL_LINE_STATS_CACHE.set_index('feature', inplace=True)
    meanStds = _CELL_LINE_STATS_CACHE
    stats = meanStds.loc[cellLineFeatures.index]
    cellLineFeatures = (cellLineFeatures - stats['mean']) / stats['std']
    return np.array(cellLineFeatures)


def _sim(d1, d1_con, d2, d2_con, c, model, cellLineAE, chembertaEncoder, drug_tokenizer, embeddings, mapping):
    s1 = get_smiles_almanac(d1, {}, mapping)
    s2 = get_smiles_almanac(d2, {}, mapping)
    try:
        c_f = prepareCellLine(c)
    except Exception as e:
        return [False]
    print(c)
    # c_f = cell_line_df.loc[c].values
    cell_line_features = torch.tensor(c_f, dtype=torch.float32, device=device)
    
    with torch.no_grad():
        # d1_embeddings = drug_tokenizer(s1[1], return_tensors="pt", padding="max_length", truncation=True).to(device)
        # d2_embeddings = drug_tokenizer(s2[1], return_tensors="pt", padding='max_length', truncation=True).to(device) if not pd.isna(d2) else d1_embeddings
        d1_embeddings = embeddings[d1]
        d2_embeddings = embeddings[d2] if not pd.isna(d2) else d1_embeddings
        
        input_ids1 = d1_embeddings["input_ids"].unsqueeze(0)
        input_ids2 = d2_embeddings["input_ids"].unsqueeze(0)
        attention_mask1 = d1_embeddings["attention_mask"].unsqueeze(0)
        attention_mask2 = d2_embeddings["attention_mask"].unsqueeze(0)
        token_type_ids1 = torch.zeros_like(d1_embeddings["input_ids"].squeeze(0))
        token_type_ids2 = torch.zeros_like(d2_embeddings["input_ids"].squeeze(0))
        d1_encoded = chembertaEncoder(input_ids=input_ids1, attention_mask=attention_mask1, token_type_ids=token_type_ids1).last_hidden_state[:,0,:]
        d2_encoded = chembertaEncoder(input_ids=input_ids2, attention_mask=attention_mask2, token_type_ids=token_type_ids2).last_hidden_state[:,0,:]
        d2_con = d2_con if not pd.isna(d2) else torch.tensor(CONC_ZERO, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
        # d1_con, d2_con = torch.log10(d1_con + 1e-12), torch.log10(d2_con + 1e-12)
        # d1_con, d2_con = (d1_con - CONC_MEAN_STDS["row"][0]) / CONC_MEAN_STDS["row"][1], (d2_con - CONC_MEAN_STDS["col"][0]) / CONC_MEAN_STDS["col"][1]

        cell_line_encoded = cellLineAE.encoder(cell_line_features)
        unnormalize = lambda x, mean, std: (x * std) + mean
        mono, combo = model(d1_encoded.to(device), d1_con, d2_encoded.to(device), d2_con, cell_line_encoded.unsqueeze(0).to(device))
        # mono = unnormalize(mono, MEAN_STDS[0][0], MEAN_STDS[0][1])
        # combo = unnormalize(combo, MEAN_STDS[0][0], MEAN_STDS[0][1])

    return mono, combo

def pcc(model, cellLineAE, chembertaEncoder, drug_tokenizer, embeddings, cell_line_df, df, n=1000):
    import matplotlib.pyplot as plt
    mapping = pd.read_csv(ALMANAC_NAMES, delimiter='\t', dtype={"NSC": str, "Name": str})
    mapping['NSC'] = mapping['NSC'].str.strip()
    mapping.set_index('NSC', inplace=True)
    mapping = mapping.groupby('NSC')['Name'].apply(list).to_dict()
    
    # oneil_almanac_df = oneil_almanac_df[oneil_almanac_df['drug_col'].notna()]
    sampled_df = df.sample(n=n)
    pred_and_true = {}
    for row in sampled_df.itertuples():
        print(f"Predicting row {row.Index}/{len(df)}")
        d1 = row.drug_row
        d1_con = torch.tensor([[row.conc_row]], dtype=torch.float32, device=device)
        d2 = row.drug_col
        d2_con = torch.tensor([[row.conc_col]], dtype=torch.float32, device=device)
        c = row.cell_line_name
        mono_pred, combo_pred = _sim(d1, d1_con, d2, d2_con, c, model, cellLineAE, chembertaEncoder, drug_tokenizer,embeddings, mapping)
        viability_pred = combo_pred.item()
        if pd.isna(d2):
            viability_pred = mono_pred.item()
        pred_and_true['d1'] = pred_and_true.get('d1', []) + [d1]
        pred_and_true['d2'] = pred_and_true.get('d2', []) + [d2]
        pred_and_true['c'] = pred_and_true.get('c', []) + [c]
        pred_and_true['pred_viability'] = pred_and_true.get('pred_viability', []) + [viability_pred]
        pred_and_true['viability'] = pred_and_true.get('viability', []) + [row.viability]
    mean, std = MEAN_STDS[0]
    true_vals = (np.array(pred_and_true['viability']) * std) + mean
    pred_vals = (np.array(pred_and_true['pred_viability']) * std) + mean

    plt.figure(figsize=(8,8))
    plt.scatter(true_vals, pred_vals, label='viability', color='blue')
    pcc = np.corrcoef(true_vals, pred_vals)[0, 1]
    plt.title(f'Viability Prediction (PCC: {pcc:.4f})')
    plt.axline((0,0), slope=1, color='red', linestyle='--', label='PCC Line')
    plt.axis('equal')
    plt.xlabel('True Viability')
    plt.ylabel('Predicted Viability')
    plt.legend()
    plt.grid()
    plt.savefig('viability_pcc.png')


def predict_viabilities_multi_gpu(
    model,
    cellLineAE,
    chembertaEncoder,
    drug_tokenizer,
    df,
    drug_embeddings,
    batch_size=256
):
    num_gpus = torch.cuda.device_count()
    main_device = torch.device("cuda:0" if num_gpus > 0 else "cpu")

    if num_gpus > 1:
        print(f"{num_gpus} GPUs available.")
        model = torch.nn.DataParallel(model)
        chembertaEncoder = torch.nn.DataParallel(chembertaEncoder)
        cellLineAE = torch.nn.DataParallel(cellLineAE)

    model.to(main_device).eval()
    chembertaEncoder.to(main_device).eval()
    cellLineAE.to(main_device).eval()

    cell_cache = {}
    encoder = cellLineAE.module.encoder if num_gpus > 1 else cellLineAE.encoder

    with torch.no_grad():
        for c in df['cell_line_name'].unique():
            c_f = prepareCellLine(c)
            c_tensor = torch.tensor(
                c_f, dtype=torch.float32, device=main_device
            ).unsqueeze(0)
            cell_cache[c] = encoder(c_tensor)

    df = df.copy()
    # df['conc_row_n'] = np.log10(pd.to_numeric(df['conc_row'], errors='coerce') + 1e-12)
    # df['conc_col_n'] = np.log10(pd.to_numeric(df['conc_col'], errors='coerce') + 1e-12)

    # df['conc_row_n'] = (
    #     df['conc_row_n'] - CONC_MEAN_STDS['row'][0]
    # ) / CONC_MEAN_STDS['row'][1]

    # df['conc_col_n'] = (
    #     df['conc_col_n'] - CONC_MEAN_STDS['col'][0]
    # ) / CONC_MEAN_STDS['col'][1]

    preds = []

    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i + batch_size]

        input_ids_row, attn_row, tti_row = [], [], []
        input_ids_col, attn_col, tti_col = [], [], []
        conc_row, conc_col, mono_mask = [], [], []

        for _, row in batch.iterrows():
            d1 = str(row['drug_row'])
            d2 = row['drug_col']

            is_mono = (
                pd.isna(d2)
                or row['conc_col'] == 0
                or row['drug_row'] == row['drug_col']
            )

            # Drug row
            emb_row = drug_embeddings[d1]
            input_ids_row.append(emb_row["input_ids"].squeeze(0))
            attn_row.append(emb_row["attention_mask"].squeeze(0))
            tti_row.append(torch.zeros_like(emb_row["input_ids"].squeeze(0)))

            # Drug col
            if is_mono:
                emb_col = emb_row
            else:
                emb_col = drug_embeddings[str(d2)]

            input_ids_col.append(emb_col["input_ids"].squeeze(0))
            attn_col.append(emb_col["attention_mask"].squeeze(0))
            tti_col.append(torch.zeros_like(emb_col["input_ids"].squeeze(0)))

            c_r = row['conc_row']
            c_c = row['conc_col'] if not is_mono else CONC_ZERO

            conc_row.append(c_r)
            conc_col.append(c_c)
            mono_mask.append(is_mono)

        # Stack tensors
        input_ids_row = torch.stack(input_ids_row).to(main_device)
        attn_row = torch.stack(attn_row).to(main_device)
        tti_row = torch.stack(tti_row).to(main_device)

        input_ids_col = torch.stack(input_ids_col).to(main_device)
        attn_col = torch.stack(attn_col).to(main_device)
        tti_col = torch.stack(tti_col).to(main_device)

        conc_row = torch.tensor(conc_row, dtype=torch.float32, device=main_device).unsqueeze(1)
        conc_col = torch.tensor(conc_col, dtype=torch.float32, device=main_device).unsqueeze(1)

        mono_mask = torch.tensor(mono_mask, dtype=torch.bool, device=main_device)

        cell_encs = torch.cat(
            [cell_cache[c] for c in batch['cell_line_name']],
            dim=0
        )

        with torch.no_grad():
            d1_enc = chembertaEncoder(
                input_ids=input_ids_row,
                attention_mask=attn_row,
                token_type_ids=tti_row
            ).last_hidden_state[:, 0, :]

            d2_enc = chembertaEncoder(
                input_ids=input_ids_col,
                attention_mask=attn_col,
                token_type_ids=tti_col
            ).last_hidden_state[:, 0, :]

            pred_mono, pred_combo = model(
                d1_enc, conc_row, d2_enc, conc_col, cell_encs
            )

            batch_preds = torch.where(
                mono_mask,
                pred_mono.view(-1),
                pred_combo.view(-1)
            )

        preds.extend(batch_preds.cpu().numpy())

    # preds = np.array(preds)
    # preds = preds * MEAN_STDS[0][1] + MEAN_STDS[0][0]

    df['predicted_viability'] = preds
    df.drop(columns=['conc_row_n', 'conc_col_n'], inplace=True)

    return df


def remove_module_prefix(state_dict):
    new_state_dict = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith('module.'):
            # Remove 'module.' from the beginning of the key
            new_key = key[7:] 
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value
    return new_state_dict

def load_models(path, fold=0):
    chemberta_model = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
    tokenizer = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
    mtlSynergy = MTLSynergy3(WEIGHTS[0], input_dim=MTLSynergy_InputDim+2).to(device)
    embeddings = torch.load('./data/oneil_almanac_embeddings.pt', map_location=device)
    cell_line_df = pd.read_csv(CCLE_DRUGCOMB_FILTERED, index_col=0)

    state_dict = torch.load(f'{path}/fold_{fold}.pth', map_location=device)
    cellLineAE_state_dict = state_dict['cellline']
    chemberta_state_dict = state_dict['chemberta']
    mtl_state_dict = state_dict['model']


    mtlSynergy.load_state_dict(mtl_state_dict)
    mtlSynergy.eval()
    cellLineAE.load_state_dict(cellLineAE_state_dict)
    cellLineAE.eval()
    chemberta_model.load_state_dict(chemberta_state_dict)
    chemberta_model.eval()
    return mtlSynergy, cellLineAE, chemberta_model, tokenizer, embeddings, cell_line_df

def mono_and_split(df, split):
    mono = df[
        df['drug_col'].isna() |
        (df['conc_col'] == 0) |
        (df['drug_row'] == df['drug_col'])
    ]
    return pd.concat([mono, split])

def split_mono_combo(df):
    mono = df[
        df['drug_col'].isna() |
        (df['conc_col'] == 0) |
        (df['drug_row'] == df['drug_col'])
    ]
    combo = df.drop(mono.index)
    return mono, combo

def pcc_from_ready_data(df):
    import matplotlib.pyplot as plt
    import numpy as np

    true_vals = df['viability'].values
    pred_vals = df['predicted_viability'].values
    
    mean, std = MEAN_STDS[0]
    true_vals = (true_vals * std) + mean
    pred_vals = (pred_vals * std) + mean

    pcc = np.corrcoef(true_vals, pred_vals)[0, 1]
    
    plt.figure(figsize=(8, 8))
    
    hb = plt.hexbin(true_vals, pred_vals, gridsize=100, cmap='Blues', mincnt=1)
   
    cb = plt.colorbar(hb, label='Number of Predictions')
    
    plt.title(f'Viability Prediction Density (PCC: {pcc:.4f})')
    
    plt.axline((0, 0), slope=1, color='red', linestyle='--', label='Identity Line (y=x)')
    
    plt.axis('equal')
    plt.xlabel('True Viability')
    plt.ylabel('Predicted Viability')
    
    plt.legend(loc='upper left')
    plt.grid(True, linestyle=':', alpha=0.7)
    

    plt.savefig('viability_pcc_ready.png', bbox_inches='tight', dpi=300)
    plt.close()
    
def print_mse(preds, true_vals):
    mse = np.mean((preds - true_vals) ** 2)
    print(f'MSE: {mse:.4f}')

if __name__ == "__main__":
    oneil_almanac_df = pd.read_csv(
        # './data/oneil_almanac_ccle_filtered.csv',
        # './data/oneil_almanac_ccle_filtered_normalized.csv',
        # './data/processed_loewe_data_mt.csv',
        # './data/second_fold_test_data.csv',
        './data/oneil_almanac_ccle_filtered_predictions.csv',
        delimiter=",",
        dtype={
            "drug_row": str,
            "conc_row": float,
            "drug_col": str,
            "conc_col": float,
            "cell_line_name": str,
            "viability": float,
        },
    )
    # pcc_from_ready_data(oneil_almanac_df)
    # mono, combo = split_mono_combo(oneil_almanac_df)
    # drug_embeddings = torch.load(ONEIL_ALMANAC_EMBEDDINGS, map_location=device)
    # model_path = "./save/chp7"
    # mtlSynergy, cellLineAE, chemberta_model, tokenizer, embeddings, cell_line_df = load_models(model_path, fold=1)
    # print_mse(oneil_almanac_df['predicted_viability'].values, oneil_almanac_df['viability'].values)
    # pcc(mtlSynergy, cellLineAE, chemberta_model, tokenizer, embeddings, cell_line_df, df=oneil_almanac_df, n=1000)
    # pcc(mtlSynergy, cellLineAE, chemberta_model, tokenizer, embeddings, cell_line_df, df=combo, n=1000)
    # pred_df = predict_viabilities_multi_gpu(mtlSynergy, cellLineAE, chemberta_model, tokenizer, oneil_almanac_df, drug_embeddings, batch_size=128)
    # pred_df.to_csv('./data/oneil_almanac_ccle_filtered_predictions.csv', index=False)
