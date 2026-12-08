# DeepViability

## Reproducing the paper

Source data (download separately, too large to host):
- NCI-ALMANAC: https://dtp.cancer.gov/ncialmanac/
- O'Neil: supplementary material of O'Neil et al., Mol Cancer Ther 15:1155 (2016)
- CCLE expression: DepMap 22Q2, https://depmap.org/portal/

Run `Preprocess_Data.py` to build the filtered corpus (125 compounds,
64 cell lines), then `get_outer_test_sets.py` to regenerate the 3x3
nested CV splits. Random seeds and all hyperparameters are in
`config.yaml`.

Training entry points:
- `DeepViability_train.py` — two-head configuration (main results)
- `DeepViability_single_head_train.py` — single-task ablation
- `DeepViability_single_head_size_ab_train.py` — network-size ablation
- `DeepViability_BC_ab_train.py` — lambda ablation

## Initialization

Create a conda environment using python version 3.13.2 and install the packages inside the requirements.txt file using the setup.sh file.

### Model Weights

Make sure the model weights are stored in the save folder similar to this.

```Markdown
save/
├── DeepViability/
│   ├── chp2/
│       ├── weights1.pth
│       ├── weights2.pth
│   ├── model_v1_weights.pth
│   ├── model_v2_weights.pth
│   ├── ...
├── AutoEncoder/
│   ├── CellLineAE_weights.pth
│   ├── DrugAE_weights.pth
│   ├── ...
```

## Usage

Make sure the config file is curated to your needs. Then, navigate to the project's folder in a terminal (CMD on Windows) and execute this command to perform a simulation:

```bash
python3 run_simulation.py 
```

**Flags:**

- **`--drug1`, `-d1`**  
  First drug. If there are spaces in the drug name, replace them with underscores.
  
- **`--smiles1`, `-s1`**  
  SMILES string of the first drug.

- **`--drug2`, `-d2`** *(Optional)*  
  Second drug. If there are spaces in the drug name, replace them with underscores.

- **`--smiles2`, `-s2`** *(Optional)*  
  SMILES string of the second drug.

- **`--cell_line`, `-c`**  
  Cell line that the drug combination is being tested on.

- **`--model_version`, `-v`**
  `'1'` is the paper's original model, `'2'` is with ChemBERTa and expanded dataset, and `'3'` is with ChemBERTa, expanded dataset, and more outputs (Bliss, HSA, ZIP, and IC50).

## Credits

This project is a fork of [MTLSynergy](https://github.com/TOJSSE-iData/MTLSynergy), originally developed by [nianwuuo](https://github.com/nianwuluo).
