from glob import glob
import pandas as pd
from os import path

from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_patients_df

pheno_abbr = {
    "M2_Macrophages": "M2 mac.",
    "AP_M2_Macrophages": "AP. M2 mac.",
    "Tumor_proliferating_cells": "Tumor prolif. cells",
    "Tumor_cells": "Tumor cells"
}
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

    # Create phenotype tuple labels with abbreviations
    stacked_df['Phenotype Tuple'] = stacked_df['Phenotype A'].map(pheno_abbr) + ' ↔ ' + stacked_df['Phenotype B'].map(pheno_abbr)

    # Create grouped boxplot
    fig, ax = plt.subplots(figsize=(8, 3.8))
    palette = {'pos': '#80EF80', 'neg': '#E0115F'}
    sns.boxplot(data=stacked_df, x='Phenotype Tuple', y='Interaction/mm²', hue='Response', ax=ax,
                palette=palette, showfliers=False, legend=False, width=0.8, gap=0.12)
    sns.stripplot(data=stacked_df, x='Phenotype Tuple', y='Interaction/mm²', hue='Response',
                  dodge=True, palette=palette, alpha=0.7, size=5, ax=ax, legend=False)

    # Add subticks for Resp./Non-Resp. above main xticks
    n_tuples = len(pheno_tuples)
    y_pos = ax.get_ylim()[0] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.012
    for i in range(n_tuples):
        ax.text(i - 0.2, y_pos, 'Non-Resp.', ha='center', va='top', fontsize=9, transform=ax.transData)
        ax.text(i + 0.2, y_pos, 'Resp.', ha='center', va='top', fontsize=9, transform=ax.transData)

    # Add p-value brackets
    y_max = stacked_df['Interaction/mm²'].max()
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    for idx, stat in enumerate(stats):
        x = idx
        y = y_max + y_range * 0.05
        ax.plot([x - 0.2, x - 0.2, x + 0.2, x + 0.2], [y, y + y_range * 0.02, y + y_range * 0.02, y], 'k-', linewidth=1)
        ax.text(x, y + y_range * 0.03, f"$p$={stat['p-value']:.3f}", ha='center', fontsize=8,
                color='red' if stat['p-value'] < 0.05 else 'black')

    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.tick_params(axis='x', pad=15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig("stats/boxplot.png", dpi=330, transparent=True)