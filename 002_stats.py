from glob import glob
import pandas as pd
from os import path

from utils import load_patients_df
from scipy.stats import mannwhitneyu

patients_df = load_patients_df("../080-QUPATH_VS_SCIMAP/patients.csv")
patients_dict = patients_df.set_index('SampleId').T.to_dict()

if __name__ == '__main__':
    file_list = glob("interaction_matrix/*.csv")
    responder_list = []
    nonresponder_list = []
    dfs = {}
    pheno_list = None
    for file_path in file_list:
        slug = path.basename(file_path).replace('.csv', '')
        response = load_patients_df(file_path)
        (responder_list if patients_dict[slug]['Response'] == 'pos' else nonresponder_list).append(slug)
        dfs[slug] = pd.read_csv(file_path, index_col=0)
        pheno_list = dfs[slug].index.tolist()
    print()
    # Compute pheno x pheno stats
    stats = []
    for pheno_a in pheno_list:
        for pheno_b in pheno_list:
            if pheno_list.index(pheno_b) < pheno_list.index(pheno_a):
                continue  # avoid duplicate pairs
            responder_values = [dfs[slug].loc[pheno_a, pheno_b] for slug in responder_list]
            nonresponder_values = [dfs[slug].loc[pheno_a, pheno_b] for slug in nonresponder_list]
            mean_responder = sum(responder_values) / len(responder_values) if len(responder_values) > 0 else 0
            mean_nonresponder = sum(nonresponder_values) / len(nonresponder_values) if len(nonresponder_values) > 0 else 0
            u, p = mannwhitneyu(responder_values, nonresponder_values, alternative='two-sided')
            stats.append({
                'Phenotype A': pheno_a,
                'Phenotype B': pheno_b,
                'Mean Responder': mean_responder,
                'Mean Non-Responder': mean_nonresponder,
                'Mann-Whitney U': u,
                'p-value': p
            })
    stats_df = pd.DataFrame(stats)
    stats_df.sort_values('p-value', inplace=True)
    stats_df.to_csv("stats/responder_vs_nonresponder.csv", index=False)
    print("Done")