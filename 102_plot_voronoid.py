import pandas as pd
from glob import glob
from os.path import basename
import json
import numpy as np
import freud
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, MultiPolygon as ShapelyMultiPolygon
from shapely.ops import unary_union
import math

from utils import load_patients_df, shrunk_slug_to_real_slug

patients_df = load_patients_df("../080-QUPATH_VS_SCIMAP/patients.csv")
patients_dict = patients_df.set_index('SampleId').T.to_dict()

# Colors for cell types (with alpha channel for matplotlib conversion)
M2_COLOR = '#F4A327'  # Orange
TUMOR_PROL_COLOR = '#EF4C9E'  # Pink


def hex_to_rgba(hex_color, alpha):
    """Convert hex color to RGBA tuple with specified alpha."""
    hex_color = hex_color.lstrip('#')
    rgb = tuple(int(hex_color[i:i+2], 16) / 255 for i in (0, 2, 4))
    return (*rgb, alpha)


def calculate_opacity(neighbor_count):
    """Linear interpolation: 0→0, 1→0.33, 2→0.67, 3+→1.0."""
    return min(neighbor_count / 3.0, 1.0)


def extract_roi_from_parent(parent_region):
    """Extract ROI number from Parent Region string."""
    import re
    match = re.search(r'(\d+)$', parent_region)
    return int(match.group(1)) if match else None


def load_geojson_region(geojson_file, roi):
    """Load and extract parent region polygon from GeoJSON."""
    with open(geojson_file) as f:
        data = json.load(f)

    for feature in data:
        if feature['properties'].get('classification', {}).get('name') is None:
            region_name = feature['properties'].get('name', '')
            if region_name == f'Region{roi}' or region_name == f'Region{str(roi).zfill(2)}':
                return feature
    return None


def geojson_to_shapely(feature):
    """Convert GeoJSON feature to Shapely polygon."""
    polygons = []
    geometry = feature['geometry']
    coords = geometry['coordinates']

    if geometry['type'] == 'MultiPolygon':
        for polygon in coords:
            exterior, *holes = polygon
            polygons.append(Polygon(exterior, holes))
    elif geometry['type'] == 'Polygon':
        exterior, *holes = coords
        polygons.append(Polygon(exterior, holes))

    return unary_union(polygons) if len(polygons) > 1 else polygons[0]


def compute_voronoi_with_opacity(df_roi, geojson_file, roi):
    """Compute Voronoi tessellation with opacity based on neighbor counts."""
    # Use ALL cells, not just target types
    all_cells = df_roi.copy()

    if len(all_cells) == 0:
        return None, None, None, None, None

    # Calculate opacity for each cell based on phenotype
    def get_opacity(row):
        if row['Phenotype'] == 'M2_Macrophages':
            return calculate_opacity(row['Num_Tumor_proliferating_cells_within_15um'])
        elif row['Phenotype'] == 'Tumor_proliferating_cells':
            return calculate_opacity(row['Num_M2_Macrophages_within_15um'])
        else:
            # Other phenotypes have full opacity
            return 1.0

    all_cells['opacity'] = all_cells.apply(get_opacity, axis=1)

    # Prepare points for freud
    points = np.zeros((len(all_cells), 3))
    points[:, 0] = all_cells['Centroid X'].values
    points[:, 1] = all_cells['Centroid Y'].values
    points[:, 2] = 0

    # Center points
    x_center = (points[:, 0].min() + points[:, 0].max()) / 2
    y_center = (points[:, 1].min() + points[:, 1].max()) / 2
    points_centered = points.copy()
    points_centered[:, :2] -= [x_center, y_center]

    # Create freud box and compute Voronoi
    x_range = np.ptp(points_centered[:, 0])
    y_range = np.ptp(points_centered[:, 1])
    box = freud.box.Box(Lx=x_range * 1.2, Ly=y_range * 1.2, is2D=True)

    voro = freud.locality.Voronoi()
    voro.compute((box, points_centered))

    # Load parent region for clipping
    parent_feature = load_geojson_region(geojson_file, roi)
    if parent_feature is None:
        raise ValueError(f"No parent region found for ROI {roi}")

    parent_shape = geojson_to_shapely(parent_feature)

    # Clip Voronoi cells and prepare plotting data
    clipped_cells, colors, opacities = [], [], []

    for i, cell in enumerate(voro.polytopes):
        # Transform back to original coordinates
        cell_coords = cell[:, :2].copy()
        cell_coords += [x_center, y_center]

        # Clip to parent region
        voronoi_poly = Polygon(cell_coords)
        clipped = voronoi_poly.intersection(parent_shape)

        if not clipped.is_empty:
            clipped_cells.append(clipped)

            # Assign color and opacity based on phenotype
            phenotype = all_cells.iloc[i]['Phenotype']
            opacity = all_cells.iloc[i]['opacity']

            if phenotype == 'M2_Macrophages':
                base_color = M2_COLOR
            elif phenotype == 'Tumor_proliferating_cells':
                base_color = TUMOR_PROL_COLOR
            else:
                # All other phenotypes are white
                base_color = '#FFFFFF'

            colors.append(hex_to_rgba(base_color, opacity))
            opacities.append(opacity)

    return clipped_cells, colors, opacities, parent_shape, len(all_cells)


def plot_voronoi_roi(ax, cells, colors, parent_shape, roi, sample_name):
    """Plot Voronoi cells with varying opacity on given axis."""
    # Draw clipped Voronoi cells
    for cell, color in zip(cells, colors):
        if isinstance(cell, Polygon):
            x, y = cell.exterior.xy
            ax.fill(x, y, edgecolor='black', facecolor=color, linewidth=0.1)
        elif isinstance(cell, ShapelyMultiPolygon):
            for poly in cell.geoms:
                x, y = poly.exterior.xy
                ax.fill(x, y, edgecolor='black', facecolor=color, linewidth=0.1)

    # Draw parent region boundary
    if isinstance(parent_shape, Polygon):
        x, y = parent_shape.exterior.xy
        ax.plot(x, y, 'r-', linewidth=1.2)
    elif isinstance(parent_shape, ShapelyMultiPolygon):
        for poly in parent_shape.geoms:
            x, y = poly.exterior.xy
            ax.plot(x, y, 'r-', linewidth=1.2)

    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title(f'ROI {roi}', fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])

    # Add scale bar (assuming 1 pixel = 0.5 µm)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_range = xlim[1] - xlim[0]

    scale_length = 10 ** np.floor(np.log10(x_range / 5))
    if x_range / scale_length > 10:
        scale_length *= 2

    bar_x = xlim[0] + x_range * 0.05
    bar_y = ylim[0] + (ylim[1] - ylim[0]) * 0.05

    ax.plot([bar_x, bar_x + scale_length], [bar_y, bar_y], 'k-', linewidth=3)
    scale_um = int(scale_length * 0.5)
    ax.text(bar_x + scale_length / 2, bar_y + (ylim[1] - ylim[0]) * 0.02,
            f'{scale_um} μm', ha='center', va='bottom', fontsize=10, fontweight='bold')


if __name__ == '__main__':
    sample_list_datas = glob("m2_tumprol_data/*.csv")
    # sample_list_datas = [f for f in sample_list_datas if "1580B1" in f]
    sample_list_datas = [(basename(f).replace('.csv', '').replace('XX', ''), f) for f in sample_list_datas]
    sample_list_datas = [(next(iter(glob(f"../127-GEOJSON-TUTORIAL/geojson/*{slug}*"))), slug, data_file)
                          for slug, data_file in sample_list_datas]

    for geojson_file, shrunk, data_file in sample_list_datas[1:]:
        sample_id = shrunk_slug_to_real_slug(shrunk)
        response = {
            "pos": "Responder",
            "neg": "Non-responder"
        }[patients_dict[sample_id]['Response']]
        print(f"Processing {shrunk}...")

        # Load data and extract ROI information
        df = pd.read_csv(data_file)
        df['ROI'] = df['Parent Region'].apply(extract_roi_from_parent)
        available_rois = sorted(df['ROI'].unique())

        print(f"  Found {len(available_rois)} ROIs: {available_rois}")

        # Create figure with dynamic layout
        ncols = min(4, len(available_rois))
        nrows = math.ceil(len(available_rois) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows))
        axes = axes.flatten() if len(available_rois) > 1 else [axes]

        # Process each ROI
        for i, roi in enumerate(available_rois):
            print(f"  Processing ROI {roi}...")
            df_roi = df[df['ROI'] == roi]

            result = compute_voronoi_with_opacity(df_roi, geojson_file, roi)
            if result[0] is None:
                axes[i].axis('off')
                axes[i].text(0.5, 0.5, f'ROI {roi}\n(No cells)',
                           ha='center', va='center', transform=axes[i].transAxes)
                continue

            cells, colors, opacities, parent_shape, n_cells = result
            plot_voronoi_roi(axes[i], cells, colors, parent_shape, roi, sample_id)
            print(f"    Plotted {len(cells)} cells")

        # Hide unused subplots
        for i in range(len(available_rois), len(axes)):
            axes[i].axis('off')

        fig.suptitle(f'{sample_id} - {response}', fontsize=16, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        # Save figure
        output_file = f"voronoids/{sample_id}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"  Saved: {output_file}\n")
