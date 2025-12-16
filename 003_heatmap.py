

from glob import glob
import pandas as pd
from os import path
import matplotlib.pyplot as plt
from utils import load_patients_df

patients_df = load_patients_df("../080-QUPATH_VS_SCIMAP/patients.csv")
patients_dict = patients_df.set_index('SampleId').T.to_dict()

if __name__ == '__main__':

    stacked = []
    for file_path in glob("interaction_matrix/*.csv"):
        slug = path.basename(file_path).replace('.csv', '')
        df = pd.read_csv(file_path, index_col=0)
        pheno_list = df.index.tolist()
        for pheno_a in pheno_list:
            for pheno_b in pheno_list:
                stacked.append({
                    'SampleId': slug,
                    'Response': patients_dict[slug]['Response'],
                    'Phenotype A': pheno_a,
                    'Phenotype B': pheno_b,
                    'Interaction Count': df.loc[pheno_a, pheno_b]
                })
    stacked_df = pd.DataFrame(stacked)

    # Create an unstacked dataframe by considering the medium
    pheno_list = stacked_df['Phenotype A'].unique().tolist()
    median_matrices = {
        'pos': pd.DataFrame(0, index=pheno_list, columns=pheno_list),
        'neg': pd.DataFrame(0, index=pheno_list, columns=pheno_list)
    }
    for response in ['pos', 'neg']:
        subset = stacked_df[stacked_df['Response'] == response]
        for pheno_a in pheno_list:
            for pheno_b in pheno_list:
                values = subset[
                    ((subset['Phenotype A'] == pheno_a) &
                    (subset['Phenotype B'] == pheno_b))
                ]['Interaction Count'].values
                median = pd.Series(values).median() if len(values) > 0 else 0
                median_matrices[response].loc[pheno_a, pheno_b] = median

    print(subset)

    # Plot a simple heatmap of the median matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))