from scipy.spatial import KDTree
import numpy as np
import pandas as pd
from collections import Counter
from utils import shrunk_slug_to_real_slug
# from itertools import combinations_with_replacement, combinations # use later

def compute_cell_cell_interactions(df, radius_in_micrometer=15, pixel_size=0.5, x_col='Centroid X', y_col='Centroid Y', phenotype_col='Phenotype', sample_col='imageid', parent_region_col='Parent Region', parent_area_col='Parent Area µm^2'):
    radius_in_pixels = radius_in_micrometer / pixel_size
    sample_list = df[sample_col].unique()
    pheno_list = df[phenotype_col].unique()
    for sample in sample_list:
        print(f"Processing sample: {sample}")
        sample_df = df[df[sample_col] == sample].copy().reset_index(drop=True)
        # Fetch the areas
        parent_regions = sample_df[[parent_region_col, parent_area_col]].drop_duplicates()
        total_area_um2 = parent_regions[parent_area_col].sum()
        total_area_mm2 = total_area_um2 / 1e6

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
            # Normalize by area in mm^2
            # matrix = matrix / total_area_mm2
            sample_slug = shrunk_slug_to_real_slug(sample)
            outfile = f"interaction_matrix_raw/{sample_slug}.csv"
            matrix.to_csv(outfile)


if __name__ == '__main__':
    # The same input file as used in the neighborhood analyis
    df = pd.read_csv("../126-NHOOD-WSA/nhood_datasets/nhood_input_data.csv")
    compute_cell_cell_interactions(df)
    print("Done.")