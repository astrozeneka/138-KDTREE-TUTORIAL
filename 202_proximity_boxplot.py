from glob import glob
import pandas as pd
from os import path

from scipy.stats import mannwhitneyu

from utils import load_patients_df

pheno_tuples = [
    ("M2_Macrophages", "Tumor_proliferating_cells"),
    ("M2_Macrophages", "Tumor_cells"),
    ("AP_M2_Macrophages", "Tumor_proliferating_cells"),
    ("AP_M2_Macrophages", "Tumor_cells")
]
patients_df = load_patients_df("../080-QUPATH_VS_SCIMAP/patients.csv")
patients_dict = patients_df.set_index('SampleId').T.to_dict()

if __name__ == '__main__':

    file_list = glob("interaction_matrix/*.csv")
    responder_list = []
    nonresponder_list = []
    stacked = []
    for file_path in file_list:
        slug = path.basename(file_path).replace('.csv', '')
        response = patients_dict[slug]['Response']
        df = pd.read_csv(file_path, index_col=0)
        for pheno_a, pheno_b in pheno_tuples:
            stacked.append({
                'Sample': slug,
                'Response': response,
                'Phenotype A': pheno_a,
                'Phenotype B': pheno_b,
                'Interaction/mm²': df.loc[pheno_a, pheno_b]
            })
    stacked_df = pd.DataFrame(stacked)

    stats = []
    for pheno_a, pheno_b in pheno_tuples:
        sub_stacked = stacked_df[
            (stacked_df['Phenotype A'] == pheno_a) &
            (stacked_df['Phenotype B'] == pheno_b)
        ]
        responder_values = sub_stacked[sub_stacked['Response'] == 'pos']['Interaction/mm²'].values
        nonresponder_values = sub_stacked[sub_stacked['Response'] == 'neg']['Interaction/mm²'].values
        u, p = mannwhitneyu(responder_values, nonresponder_values, alternative='two-sided')
        stats.append({
            'Phenotype A': pheno_a,
            'Phenotype B': pheno_b,
            'Mann-Whitney U': u,
            'p-value': p,
            'Responder values': responder_values,
            'Non-Responder values': nonresponder_values
        })
        print()
    print()