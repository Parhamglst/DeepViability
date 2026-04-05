import pandas as pd

def sanity_check(main_df, processed_df):
    """
    Sanity check to ensure processed synergy scores match original data.
    """
    merged_df = pd.merge(
        main_df,
        processed_df,
        on=['drug_row', 'drug_col', 'cell_line_name', 'conc_row', 'conc_col'],
        suffixes=('_orig', '_proc')
    )
    
    discrepancies = merged_df[
        merged_df['viability_orig'] != merged_df['viability_proc']
    ]
    
    if discrepancies.empty:
        print("Sanity Check Passed: All synergy scores match.")
    else:
        print("Sanity Check Failed: Discrepancies found in the following entries:")
        print(discrepancies[['drug_row', 'drug_col', 'cell_line_name', 'conc_row', 'conc_col', 'viability_orig', 'viability_proc']])
        



if __name__ == "__main__":
    main_df = pd.read_csv('./data/oneil_almanac_ccle_filtered.csv', delimiter=",",
        dtype={
            "drug_row": str,
            "conc_row": float,
            "drug_col": str,
            "conc_col": float,
            "cell_line_name": str,
            "viability": float,
        })
    processed_df = pd.read_csv('./data/processed_loewe_data_mt.csv', delimiter=",", dtype={
            "drug_row": str,
            "conc_row": float,
            "drug_col": str,
            "conc_col": float,
            "cell_line_name": str,
            "viability": float,
        })
    sanity_check(main_df, processed_df)