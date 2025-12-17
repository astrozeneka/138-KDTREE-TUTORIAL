import numpy as np
import freud
import matplotlib.pyplot as plt
import matplotlib


if __name__ == '__main__':
    """points = np.array([
        [-0.5, -0.5],
        [0.5, -0.5],
        [-0.5, 0.5],
        [0.5, 0.5]])
    plt.scatter(points[:, 0], points[:, 1])
    plt.title('Points')
    plt.xlim((-1, 1))
    plt.ylim((-1, 1))
    # plt.show()
    points = np.hstack((points, np.zeros((points.shape[0], 1))))

    L = 2
    box = freud.box.Box.square(L)
    voro = freud.locality.Voronoi()
    # Determine the Voronoi polytopes
    voro.compute((box, points))
    cells = voro.polytopes
    print(cells)"""
    pass

def draw_voronoi(box, points, cells, nlist=None, color_by_sides=False, outfile=None, ax=None):
    if ax is None:
        ax = plt.gca()
    # Draw Voronoi cells
    patches = [plt.Polygon(cell[:, :2]) for cell in cells]
    patch_collection = matplotlib.collections.PatchCollection(patches, edgecolors='black', alpha=0.4, linewidths=0.0)
    cmap = plt.cm.viridis
    if color_by_sides:
        colors = [len(cell) for cell in cells]
    else:
        colors = np.random.permutation(np.arange(len(patches)))
    patch_collection.set_array(np.array(colors))
    ax.add_collection(patch_collection)

    ax.set_title('Voronoi Diagram')
    ax.set_xlim((-box.Lx/2, box.Lx/2))
    ax.set_ylim((-box.Ly/2, box.Ly/2))

    # Set equal aspect and draw box
    ax.set_aspect('equal', 'datalim')
    # box_patch = plt.Rectangle([-box.Lx/2, -box.Ly/2], box.Lx, box.Ly, alpha=1, fill=None)
    # ax.add_patch(box_patch)

    # Draw neighbor lines
    if nlist is not None:
        bonds = np.asarray([points[j] - points[i] for i, j in zip(nlist.index_i, nlist.index_j)])
        box.wrap(bonds)
        line_data = np.asarray([[points[nlist.index_i[i]],
                                 points[nlist.index_i[i]]+bonds[i]] for i in range(len(nlist.index_i))])
        line_data = line_data[:, :, :2]
        line_collection = matplotlib.collections.LineCollection(line_data, alpha=0.3)
        ax.add_collection(line_collection)

    # Show colorbar for number of sides
    if color_by_sides:
        plt.colorbar(ax=ax)

    # Only save/show if not drawing on a provided subplot
    if outfile and ax == plt.gca():
        plt.savefig(outfile, dpi=330, bbox_inches='tight')
    elif ax == plt.gca():
        plt.show()

if __name__ == '__main__':
    #draw_voronoi(box, points, cells)
    pass

def draw_voronoi_by_motif(box, points, cells, motifs, colors=None, cn_dict=None, nlist=None, outfile=None, ax=None, roi=None, figtitle=None):
    if ax is None:
        ax = plt.gca()
    # Draw Voronoi cells
    patches = [plt.Polygon(cell[:, :2]) for cell in cells]
    patch_collection = matplotlib.collections.PatchCollection(patches, edgecolors='black', alpha=1, linewidths=0.05)

    # Use CN dictionary if provided, otherwise use the colors list
    if cn_dict is not None:
        # Extract colors from cn_dict based on motif values
        # Motifs are 0-indexed in data but CN keys are 1-indexed (CN1, CN2, etc.)
        color_list = []
        for motif in sorted(set(motifs)):
            cn_key = f"CN{int(motif) + 1}"
            if cn_key in cn_dict:
                color_list.append(cn_dict[cn_key][1])  # Get color from (name, color) tuple
            else:
                color_list.append('#CCCCCC')  # Default gray if not found
        cmap = matplotlib.colors.ListedColormap(color_list)
    else:
        # Use provided colors to create colormap
        cmap = matplotlib.colors.ListedColormap(colors)

    patch_collection.set_cmap(cmap)
    patch_collection.set_array(np.array(motifs))
    ax.add_collection(patch_collection)

    # ax.set_title('Voronoi Diagram')
    # Crop to data range instead of full box to hide large edge cells
    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()
    ax.set_xlim((x_min, x_max))
    ax.set_ylim((y_min, y_max))
    # invert y axis to match image coordinates
    ax.invert_yaxis()

    # Add ROI number inside frame
    if roi is not None:
        ax.text(0.05, 0.95, f'{roi}', transform=ax.transAxes,
                fontsize=12, verticalalignment='top')

    # Set equal aspect and draw box
    ax.set_aspect('equal', 'datalim')

    # Draw neighbor lines
    if nlist is not None:
        bonds = np.asarray([points[j] - points[i] for i, j in zip(nlist.index_i, nlist.index_j)])
        box.wrap(bonds)
        line_data = np.asarray([[points[nlist.index_i[i]],
                                 points[nlist.index_i[i]]+bonds[i]] for i in range(len(nlist.index_i))])
        line_data = line_data[:, :, :2]
        line_collection = matplotlib.collections.LineCollection(line_data, alpha=0.3)
        ax.add_collection(line_collection)

    # The fig title if provided
    if figtitle:
        ax.set_title(figtitle)

    # Only save/show if not drawing on a provided subplot
    if outfile and ax == plt.gca():
        plt.savefig(outfile, dpi=330, bbox_inches='tight')
    elif ax == plt.gca():
        plt.show()

    return patch_collection

def hexagonal_lattice(rows=3, cols=3, noise=0):
    # Assemble a hexagonal lattice
    points = []
    for row in range(rows*2):
        for col in range(cols):
            x = (col + (0.5 * (row % 2)))*np.sqrt(3)
            y = row*0.5
            points.append((x, y, 0))
    points = np.asarray(points)
    points += np.random.multivariate_normal(mean=np.zeros(3), cov=np.eye(3)*noise, size=points.shape[0])
    # Set z=0 again for all points after adding Gaussian noise
    points[:, 2] = 0

    # Wrap the points into the box
    box = freud.box.Box(Lx=cols*np.sqrt(3), Ly=rows, is2D=True)
    points = box.wrap(points)
    return box, points

if __name__ == '__main__':
    box, points = hexagonal_lattice(noise=0.05)
    voro = freud.locality.Voronoi()
    # Determine the Voronoi polytopes
    voro.compute((box, points))
    cells = voro.polytopes
    draw_voronoi(box, points, voro.polytopes, outfile="file.png")
    pass