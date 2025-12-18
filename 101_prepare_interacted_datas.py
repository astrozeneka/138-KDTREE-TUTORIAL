import numpy as np
import pandas as pd
from scipy.spatial import KDTree

interactions = [
    ("M2_Macrophages", "Tumor_proliferating_cells")
]

def prepare_cell_cell_intractions_data(df, pheno_a, pheno_b, outdir, radius_in_micrometer=15, pixel_size=0.5, x_col='Centroid X', y_col='Centroid Y', phenotype_col='Phenotype', sample_col='imageid', parent_region_col='Parent Region', parent_area_col='Parent Area µm^2'):
    """Instead of building a matrix, we will count the number of cell of interest around each cell"""

    sample_list = df[sample_col].unique()
    pheno_list = df[phenotype_col].unique()
    for sample in sample_list:
        sample_df = df[df[sample_col] == sample].copy().reset_index(drop=True)
        # No need areas

        # Prepare kd-tree
        coords = sample_df[[x_col, y_col]].values
        # phenotypes = sample_df[phenotype_col].values
        # object_ids = sample_df.index.values
        tree = KDTree(coords)

        # Get all neighbors for all points at once
        radius_in_pixels = radius_in_micrometer / pixel_size
        all_neighbors = tree.query_ball_point(coords, radius_in_pixels)

        sample_res = sample_df[['Object ID', sample_col, parent_region_col, parent_area_col, x_col, y_col, phenotype_col]].copy()
        for pheno in [pheno_b, pheno_a]:
            # create a set of phenotype B indices for fast lookup
            pheno_b_indices = set(np.where(sample_df[phenotype_col] == pheno)[0])
            neighbor_counts = [
                sum(1 for idx in neighbors if idx in pheno_b_indices and idx != i)
                for i, neighbors in enumerate(all_neighbors)
            ]
            sample_res[f'Num_{pheno}_within_{radius_in_micrometer}um'] = neighbor_counts

        output_path = f"{outdir}/{sample}.csv"
        sample_res.to_csv(output_path, index=False)
        print(f"Saved interaction data for sample {sample} to {output_path}")


if __name__ == '__main__':
    # The same input file as used in the neighborhood analyis
    df = pd.read_csv("../126-NHOOD-WSA/nhood_datasets/nhood_input_data.csv")
    for pheno_a, pheno_b in interactions:
        prepare_cell_cell_intractions_data(df, pheno_a, pheno_b, "m2_tumprol_data")