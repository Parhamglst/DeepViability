from synergy.combination import Loewe
from synergy.single import Hill
import pandas as pd
from Preprocess_Data import ONEIL_ALMANAC_CCLE_FILTERED
from transformers import AutoModel, RobertaTokenizer
from Summarize_logs import remove_module_prefix
import torch
import Models
import numpy as np
from Models_old import MTLSynergy, MTLSynergy2, ChemBERTaEncoder, CellLineAE, DrugAE
from Summarize_viability_logs import MEAN_STDS, CONC_MEAN_STDS
from static.constant import MTLSynergy_InputDim, Ver3_MTLSynergy_InputDim, Ver3_CellAE_OutputDim, CellAE_OutputDim, DrugAE_OutputDim


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHTS = [[4096, 2048, 1024, 1024], [2048, 1024, 512, 512]]

model_path = "./save/chp5/fold_0.pth"
chemberta_path = "./save/chp5/fold_1_chemberta.pth"
cellAE_path = "./save/chp5/fold_0_cellLineAE.pth"
drugcomb_df = pd.read_csv(
    ONEIL_ALMANAC_CCLE_FILTERED,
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
mono = drugcomb_df[drugcomb_df['drug_col'].isna()]
mono_drugs = mono[['drug_row', 'cell_line_name']].drop_duplicates()
combo_df = drugcomb_df[['drug_row', 'drug_col', 'cell_line_name']]
combo_df = combo_df[combo_df['drug_col'].notna()].drop_duplicates().reset_index(drop=True)
combo_df['loewe_score'] = None
# combo_df = combo_df.sample(n=min(1000, len(combo_df)), random_state=42).reset_index(drop=True)
chemBERTaEncoder = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM", attn_implementation="eager").to(device)
tokenizer = RobertaTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
cellLineAE = CellLineAE(output_dim=CellAE_OutputDim).to(device)
mtlSynergy = Models.MTLSynergy3(WEIGHTS[0], input_dim=MTLSynergy_InputDim+2).to(device)

cellLineAE_state_dict = torch.load(cellAE_path, map_location=device)
cellLineAE_state_dict = remove_module_prefix(cellLineAE_state_dict)
chemberta_state_dict = torch.load(chemberta_path, map_location=device)
chemberta_state_dict = remove_module_prefix(chemberta_state_dict)
mtl_state_dict = torch.load(model_path, map_location=device)
mtl_state_dict = remove_module_prefix(mtl_state_dict)


chemBERTaEncoder.load_state_dict(chemberta_state_dict)
chemBERTaEncoder.eval()
cellLineAE.load_state_dict(cellLineAE_state_dict)
cellLineAE.eval()
mtlSynergy.load_state_dict(mtl_state_dict)
mtlSynergy.eval()
for index, row in combo_df.iterrows():
    drug_a = row['drug_row']
    drug_b = row['drug_col']
    cell_line = row['cell_line_name']
    
    mono_a = mono[(mono['drug_row'] == drug_a) & (mono['cell_line_name'] == cell_line)]
    mono_b = mono[(mono['drug_row'] == drug_b) & (mono['cell_line_name'] == cell_line)]
    combo = drugcomb_df[
        (drugcomb_df['drug_row'] == drug_a) & 
        (drugcomb_df['drug_col'] == drug_b) & 
        (drugcomb_df['cell_line_name'] == cell_line)
    ]
    eps = 1e-6
    combo['viability'] = combo['viability'].clip(eps, 1 - eps)
    combo['viability'] = 1 - combo['viability']
    
    if mono_a.empty or mono_b.empty or combo.empty:
        continue
    # model_d1 = model_d1.fit(mono_a['conc_row'].values, mono_a['viability'].values)
    # model_d2 = model_d2.fit(mono_b['conc_row'].values, mono_b['viability'].values)
    loewe_model = Loewe(mode = "ci", drug1_model=Hill(), drug2_model=Hill(), conc_unit='M')
    
    try:
        ci = loewe_model.fit(
            combo['conc_row'].values,
            combo['conc_col'].values,
            combo['viability'].values
        )
    except RuntimeError:
        combo_df.at[index, 'loewe_score'] = np.nan
        continue
    mask = np.isfinite(ci)
    loewe_score = np.mean((1.0 - ci[mask])) * 100

    combo_df.at[index, 'loewe_score'] = loewe_score

combo_df.to_csv("./data/loewe_synergy_scores.csv", index=False)