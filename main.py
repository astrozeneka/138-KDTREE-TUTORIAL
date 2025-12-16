from scipy.spatial import KDTree
import numpy as np
import pandas as pd
from collections import Counter
# from itertools import combinations_with_replacement, combinations # use later

def compute_cell_cell_interactions(df, radius_in_micrometer=15, pixel_size=0.5, x_col='Centroid X', y_col='Centroid Y', phenotype_col='Phenotype', sample_col='imageid'):
    radius_in_pixels = radius_in_micrometer / pixel_size
    sample_list = df[sample_col].unique()
    pheno_list = df[phenotype_col].unique()
    for sample in sample_list:
        print(f"Processing sample: {sample}")
        sample_df = df[df[sample_col] == sample].copy().reset_index(drop=True)
        coords = sample_df[[x_col, y_col]].values
        phenotypes = sample_df[phenotype_col].values
        tree = KDTree(coords)
        # Query all pairs within radius
        pairs = tree.query_pairs(r=radius_in_pixels, output_type='ndarray')
        matrix = pd.DataFrame(0, index=pheno_list, columns=pheno_list)
        if len(pairs) > 0:
            phenos_i = phenotypes[pairs[:, 0]]
            phenos_j = phenotypes[pairs[:, 1]]
            # Batch count
            pair_count = Counter(zip(phenos_i, phenos_j))
            for (pheno_a, pheno_b), count in pair_count.items():
                matrix.loc[pheno_a, pheno_b] += count
                if pheno_a != pheno_b:
                    matrix.loc[pheno_b, pheno_a] += count
            print()


if __name__ == '__main__':
    # The same input file as used in the neighborhood analyis
    df = pd.read_csv("../126-NHOOD-WSA/nhood_datasets/nhood_input_data.csv")
    compute_cell_cell_interactions(df)
    print(df.columns)
    print(df)