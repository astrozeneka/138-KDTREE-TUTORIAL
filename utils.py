import pandas as pd
import os


_phenotype_df = None
def class_to_pheno(classification, phenotype_csv="../080-QUPATH_VS_SCIMAP/phenotypes.csv"):
    global _phenotype_df
    if _phenotype_df is None:
        _phenotype_df = pd.read_csv(phenotype_csv)
    # phenotype_list = _phenotype_df['Phenotype'].tolist()
    phenotype = _phenotype_df[['Phenotype', 'Classification']].loc[_phenotype_df['Classification'] == classification]
    if not phenotype.empty:
        return phenotype['Phenotype'].values[0]
    else:
        return 'Other'

_phenotype_dict = None
def class_to_pheno_v2(classification, phenotype_csv="../080-QUPATH_VS_SCIMAP/phenotypes.csv"):
    global _phenotype_dict
    if _phenotype_dict is None:
        df = pd.read_csv(phenotype_csv)
        _phenotype_dict = pd.Series(df['Phenotype'].values, index=df['Classification']).to_dict()
    return _phenotype_dict.get(classification, 'Other')

def get_pheno_list(phenotype_csv="../080-QUPATH_VS_SCIMAP/phenotypes.csv"):
    global _phenotype_df
    if _phenotype_df is None:
        _phenotype_df = pd.read_csv(phenotype_csv)
    return _phenotype_df['Phenotype'].unique().tolist()

def load_patients_df(data_path="patients.csv"):
    df = pd.read_csv(data_path)
    return df

def get_sample_slug_from_path(file_path):
    if "proj-qupath-alignment-" in file_path:  # If the data source is in the desktop pipeline
        sample_slug = file_path[file_path.find('proj-qupath-alignment-'):].split("+")[0] \
            .replace("proj-qupath-alignment-", "").replace("_5Cycles_aligned_tschnm", "")
    else:  # in notebook pipeline
        sample_slug = os.path.basename(file_path).replace('cell_data_with_regions_and_parent_areas_', '') \
            .replace('.csv', '')
        if "_base" in sample_slug or "_T" in sample_slug or "_2T" in sample_slug:
            sample_slug = sample_slug.split("_base")[0].split("_T")[0].split("_2T")[0]
    return sample_slug

def df2adata(df, imageid="sample", additional_cols=[]):

    print(f"Loaded data with shape: {df.shape}")
    feature_cols = [
        "DAPI1",
        "Ki67",
        "-",
        "CD11c",
        "DAPI2",
        "CD3d",
        "--",
        "MHCII",
        "DAPI3",
        "CD68",
        "CD8",
        "PD1",
        "DAPI4",
        "FOXP3",
        "CD4",
        "CD20",
        "DAPI5",
        "PanCK",
        "CD163",
        "CD31"
    ]
    for col in feature_cols:
        if col + ': Cell: Mean' in df.columns:
            # rename
            df.rename(columns={col + ': Cell: Mean': col}, inplace=True)

    # Define metadata columns - mapping to your new data structure
    meta_cols = [
        'Object ID',  # CellID
        'Centroid X',  # X_centroid
        'Centroid Y',  # Y_centroid
        'Parent Region',  # Additional metadata
        'Parent Area µm^2', # Parent Area
        'Parent Classification',
        'Classification',
        'Area',
        'imageid'  # Sample slug
    ] + additional_cols

    # Check which feature columns are actually present in the data
    available_features = [col for col in feature_cols if col in df.columns]
    missing_features = [col for col in feature_cols if col not in df.columns]

    print(f"Available feature columns: {len(available_features)}")
    print(f"Available features: {available_features}")
    if missing_features:
        print(f"Missing features: {missing_features}")

    # Check metadata columns
    available_meta = [col for col in meta_cols if col in df.columns]
    missing_meta = [col for col in meta_cols if col not in df.columns]

    print(f"Available metadata columns: {available_meta}")
    if missing_meta:
        print(f"Missing metadata: {missing_meta}")

    # Extract expression data and metadata
    expr = df[available_features].copy()
    meta = df[available_meta].copy()

    # Create simplified marker names for AnnData (remove ": Cell: Mean" suffix)
    marker_names = [col.replace(': Cell: Mean', '') for col in available_features]

    # Create AnnData object
    import anndata as ad
    adata = ad.AnnData(expr.values)
    adata.var.index = marker_names  # simplified marker names

    # Set up observations (cells) metadata
    # Use Object ID as the index
    meta_indexed = meta.set_index('Object ID')
    adata.obs = meta_indexed

    # Rename coordinate columns to match scimap expectations
    if 'Centroid X' in adata.obs.columns:
        adata.obs['X_centroid'] = adata.obs['Centroid X']
    if 'Centroid Y' in adata.obs.columns:
        adata.obs['Y_centroid'] = adata.obs['Centroid Y']

    # Store spatial coordinates in obsm for squidpy compatibility
    if 'Centroid X' in adata.obs.columns and 'Centroid Y' in adata.obs.columns:
        import numpy as np
        adata.obsm['spatial'] = np.array([
            adata.obs['Centroid X'].values,
            adata.obs['Centroid Y'].values
        ]).T

    # Add sample slug to observations
    adata.obs['imageid'] = adata.obs[imageid]

    # Add all markers to uns
    adata.uns['all_markers'] = list(adata.var.index)

    # Add copy of the original data to raw
    adata.raw = adata.copy()

    return adata

def get_round_from_slug(slug):
    items = {'S19_12126B1': 'Round1', 'S19_25142A1': 'Round1', 'S19_31776B1': 'Round1', 'S20_12903C1': 'Round1', 'S20_19504A1': 'Round3', 'S20_2317A9': 'Round3', 'S20_23887A1': 'Round1', 'S20_25858B1': 'Round3', 'S20_8961A8': 'Round1', 'S21_12126A1': 'Round2', 'S21_12210A3': 'Round2', 'S21_12602A10': 'Round2', 'S21_1580B1': 'Round2', 'S21_18334A9': 'Round1', 'S21_19043A1': 'Round3', 'S21_8615C1': 'Round2', 'S21_8643A13': 'Round1', 'S22_10684A1': 'Round2', 'S22_12362A1': 'Round1', 'S22_20017A4': 'Round3', 'S22_7776A7': 'Round2', 'S23_2629A6': 'Round1', 'S23_3055A18': 'Round2', 'SP18_2074B1': 'Round3', 'SP19_4321C1': 'Round1', 'SP21_204B1': 'Round1', 'SP22_1201A1': 'Round2', 'SP22_370B1': 'Round2'}
    return items[slug]


_pheno_map = dict()
def class_to_type_v3(class_str, mode):
    global _pheno_map
    if mode not in _pheno_map:
        _pheno_map[mode] = dict()
    pheno_map = _pheno_map[mode]
    if class_str in pheno_map:
        return pheno_map[class_str]
    if class_str == "":
        return "Others"
    if "PanCK" in class_str:
        if "Ki67" in class_str:
            cell_type = "Tumor_proliferating_cells"
        else:
            cell_type = "Tumor_cells"
    elif "MHC-II" in class_str: #
        if "CD11c" in class_str:
            cell_type = "CD11+_APCs"
        elif "CD20" in class_str:
            cell_type = "CD20+_APCs"
        elif "CD68" in class_str:
            if "CD163" in class_str:
                cell_type = "CD68+CD163+_APCs"
            else:
                cell_type = "CD68+CD163-_APCs"
        else:
            cell_type = "Other_APCs"
    elif "CD68" in class_str:
        if "CD163" in class_str:
            cell_type = "M2_Macrophages"
        else:
            cell_type = "M1_Macrophages"
    elif "CD3:" in class_str or class_str.endswith("CD3"):
        if "CD8" in class_str:
            if "PD1" in class_str:
                cell_type = "Exhausted_Cytotoxic_T_cells"
            else:
                cell_type = "Cytotoxic_T_cells"
        else:
            if "CD4" in class_str:
                if "FOXP3" in class_str:
                    cell_type = "Tregs"
                else:
                    if "PD1" in class_str:
                        cell_type = "Exhausted_Helper_T_cells"
                    else:
                        cell_type = "Helper_T_cells"
            else:
                cell_type = "Other_T_cells"
    elif "CD20" in class_str:
        cell_type = "B_cells"
    elif "CD31" in class_str:
        cell_type = "Vessels"
    else:
        cell_type = "Others"
    pheno_map[class_str] = cell_type
    return cell_type

def attribute_metaphenotype_v2(class_set):
    if "PanCK" in class_set:
        if "Ki67" in class_set:
            cell_type = "Tumor_proliferating_cells"
        else:
            cell_type = "Tumor_cells"
    elif "CD3" in class_set:
        if "CD8" in class_set:
            cell_type = "Cytotoxic_T_cells"
        else:
            if "CD4" in class_set:
                if "FOXP3" in class_set:
                    cell_type = "Tregs"
                else:
                    cell_type = "Helper_T_cells"
            else:
                cell_type = "Others"
    elif "CD68" in class_set:
        if "CD163" in class_set:
            cell_type = "M2_Macrophages"
        else:
            cell_type = "M1_Macrophages"
    elif "CD31" in class_set:
        cell_type = "Vessels"
    elif "CD20" in class_set:
        cell_type = "B_cells"
    elif "MHC-II" in class_set and "CD11c" in class_set:
        cell_type = "Dendritic_Cells"
    else:
        cell_type = "Others"
    is_apc = "MHC-II" in class_set
    if is_apc:
        return [cell_type, "APCs"]
    else:
        return [cell_type]

patients_df = load_patients_df("../080-QUPATH_VS_SCIMAP/patients.csv")
patients_dict = patients_df.set_index('SampleId').T.to_dict()

def shrunk_slug_to_real_slug(shrunk):
    if shrunk[:2] == "XX":
        shrunk = shrunk[2:]
    slug_list = [k for k,v in patients_dict.items()]
    res = [r for r in slug_list if r[-len(shrunk):] == shrunk]
    if len(res) == 1:
        return res[0]
    else:
        raise "Conflicting slugs found for " + shrunk + ", found: " + ', '.join(res)