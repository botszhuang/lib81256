import meshio
import numpy as np
import matplotlib.pyplot as plt


def extract_periodic_edge_pairs(mesh, nodes, edges, tol=1e-5):
    """Finds 0-based periodic edge pairs (e0, e1) using mesh.gmsh_periodic."""
    periodic_data = getattr(mesh, "gmsh_periodic", None)
    if not periodic_data or len(edges) == 0:
        return np.empty((0, 2), dtype=np.int32)

    midpoints = 0.5 * (nodes[edges[:, 0]] + nodes[edges[:, 1]])
    midpoints_homo = np.column_stack(
        [midpoints, np.zeros(len(edges)), np.ones(len(edges))]
    )

    edge_pairs = []
    raw_points_2d = mesh.points[:, :2].astype(np.float64)

    for item in periodic_data:
        dim, _, affine, node_map = item
        if dim != 1:
            continue

        if affine is not None and len(np.ravel(affine)) == 16:
            M = np.array(affine, dtype=np.float64).reshape(4, 4)
            transformed_master = (midpoints_homo @ M.T)[:, :2]
        else:
            node_map = np.array(node_map, dtype=np.int32)
            if np.max(node_map) >= len(raw_points_2d):
                node_map = node_map - 1
            shift = np.mean(
                raw_points_2d[node_map[:, 0]] - raw_points_2d[node_map[:, 1]], axis=0
            )
            transformed_master = midpoints + shift

        for e0 in range(len(edges)):
            dists = np.linalg.norm(transformed_master - midpoints[e0], axis=1)
            e1 = int(np.argmin(dists))
            if dists[e1] < tol and e0 != e1:
                edge_pairs.append([e0, e1])

    return np.array(edge_pairs, dtype=np.int32)


def extract_raw_line_tags(mesh):
    all_line_tags = []
    if "gmsh:physical" in mesh.cell_data:
        for idx, c in enumerate(mesh.cells):
            if c.type == "line":
                tags_block = mesh.cell_data["gmsh:physical"][idx]
                all_line_tags.append(tags_block)
    if all_line_tags:
        return np.concatenate(all_line_tags).astype(np.int32)
    return np.empty(0, dtype=np.int32)


def get_edge_type(mesh, edges1D, typeID, line_tags=None):
    if line_tags is None:
        line_tags = extract_raw_line_tags(mesh)

    if len(line_tags) != len(edges1D):
        print(f"警告: line_tags 長度 ({len(line_tags)}) 與 edges1D 長度 ({len(edges1D)}) 不符！")
        if len(line_tags) == 0:
            global_indices = np.arange(len(edges1D), dtype=np.int32)
            return edges1D, global_indices
        else:
            return np.empty((0, 2), dtype=np.int32), np.empty(0, dtype=np.int32)

    global_indices = np.where(line_tags == typeID)[0].astype(np.int32)
    filtered_edges = edges1D[global_indices]

    print(f"edges[{typeID}] 共有 {len(filtered_edges)} 條邊")
    return filtered_edges, global_indices


def get_fmt(col):
    if np.issubdtype(col.dtype, np.integer):
        return "%d"
    elif np.issubdtype(col.dtype, np.floating):
        if np.all(col == col.astype(int)):
            return "%d"
        else:
            return "% 15.5e"
    return "%s"


def auto_save_txt(arr, arr_name, file_name):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        fmt = get_fmt(arr)
    else:
        fmt = [get_fmt(arr[:, i]) for i in range(arr.shape[1])]

    np.savetxt(file_name, arr, fmt=fmt, delimiter=" ")
    print(f"Saved {len(arr)} {arr_name} to {file_name} (Auto-detected fmt: {fmt})")


def prune_orphan_nodes(nodes, edges, triangles, line_tags=None):
    """檢查並自動剔除未連接任何三角形的孤立節點，並同步過濾無效線段與對應的 line_tags。"""
    if len(triangles) == 0:
        return (nodes, edges, triangles, line_tags) if line_tags is not None else (nodes, edges, triangles)

    used_nodes = np.unique(triangles)
    if len(used_nodes) == len(nodes):
        print(f"[Pass] 網格無孤立節點 (共 {len(nodes)} 個節點皆參與三角形連線)。")
        return (nodes, edges, triangles, line_tags) if line_tags is not None else (nodes, edges, triangles)

    orphan_ids = np.setdiff1d(np.arange(len(nodes)), used_nodes)
    print(f"[Warning] 偵測到 {len(orphan_ids)} 個孤立節點 (索引: {orphan_ids.tolist()})，正在自動剔除並重編索引...")

    old_to_new = np.full(len(nodes), -1, dtype=np.int32)
    old_to_new[used_nodes] = np.arange(len(used_nodes), dtype=np.int32)

    new_nodes = nodes[used_nodes]
    new_triangles = old_to_new[triangles]

    new_line_tags = line_tags
    if len(edges) > 0:
        valid_edge_mask = (old_to_new[edges[:, 0]] >= 0) & (old_to_new[edges[:, 1]] >= 0)
        if not np.all(valid_edge_mask):
            print(f"[Warning] 同步移除 {np.sum(~valid_edge_mask)} 條引用孤立點的無效線段。")
        new_edges = old_to_new[edges[valid_edge_mask]]
        if line_tags is not None and len(line_tags) == len(edges):
            new_line_tags = line_tags[valid_edge_mask]
    else:
        new_edges = edges

    if line_tags is not None:
        return new_nodes, new_edges, new_triangles, new_line_tags
    return new_nodes, new_edges, new_triangles


def nodes_to_file(mesh, nodes_file="nodes.txt"):
    nodes = mesh.points[:, :2].astype(np.float64)
    auto_save_txt(nodes, "nodes", nodes_file)
    return nodes


def edges_to_file(mesh, edges_file="edges.txt"):
    line_blocks = [c.data for c in mesh.cells if c.type == "line"]
    edges = (
        np.vstack(line_blocks).astype(np.int32)
        if line_blocks
        else np.empty((0, 2), dtype=np.int32)
    )
    auto_save_txt(edges, "edges", edges_file)
    return edges


def triangles_to_file(mesh, triangles_file="triangles.txt"):
    tri_blocks = [c.data for c in mesh.cells if c.type == "triangle"]
    triangles = (
        np.vstack(tri_blocks).astype(np.int32)
        if tri_blocks
        else np.empty((0, 3), dtype=np.int32)
    )
    auto_save_txt(triangles, "triangles", triangles_file)
    return triangles


def wall_edges_index_to_file(mesh, edges, wall_file="wall_edge_index.txt", line_tags=None):
    wall_edges, wall_global_idx = get_edge_type(mesh, edges, 3, line_tags=line_tags)
    auto_save_txt(wall_global_idx.ravel(), "wall edges index", wall_file)
    return wall_edges, wall_global_idx


def periodic_edge_pairs_to_file(mesh, nodes, periodic_edges, global_indices, edge_pairs_file="edge_pairs.txt"):
    local_pairs = extract_periodic_edge_pairs(mesh, nodes, periodic_edges)
    if len(local_pairs) > 0:
        global_pairs = global_indices[local_pairs]
    else:
        global_pairs = local_pairs

    auto_save_txt(global_pairs, "periodic edge pairs", edge_pairs_file)
    return global_pairs


# ============= PLOT ===============
def plot_line(ax, x, y, the_edges, name_tag, colorName):
    if the_edges is not None and len(the_edges) > 0:
        p_edges = the_edges.reshape(-1, 2) if the_edges.ndim == 1 else the_edges
        for row in p_edges:
            n1, n2 = row[0], row[1]
            ax.plot([x[n1], x[n2]], [y[n1], y[n2]], color=colorName, linewidth=2, zorder=4)
        ax.plot([], [], color=colorName, linewidth=2, label=name_tag)


def plot_line_label(ax, x, y, edges):
    if len(edges) > 0:
        edge_array = edges.reshape(-1, 2) if edges.ndim == 1 else edges
        for i, row in enumerate(edge_array):
            n1, n2 = row[0], row[1]
            mid_x = 0.5 * (x[n1] + x[n2])
            mid_y = 0.5 * (y[n1] + y[n2])

            ax.text(mid_x, mid_y, f"{i}", color='darkgreen', fontsize=6, fontweight='bold',
                    ha='center', va='center', zorder=11,
                    bbox=dict(boxstyle='round,pad=0.1', fc='yellow', ec='none', alpha=0.8))


def plot_mesh(nodes, triangles, edges, figName, p_edges=None, w_edges=None):
    x = nodes[:, 0]
    y = nodes[:, 1]

    fig, ax = plt.subplots(figsize=(8, 8))

    if len(triangles) > 0:
        tri_array = triangles.reshape(-1, 3) if triangles.ndim == 1 else triangles
        ax.triplot(x, y, tri_array, color='silver', linewidth=1, alpha=0.7, label='Triangles (2D)')

    ax.scatter(x, y, color='gainsboro', s=120, zorder=5, label='Nodes')

    if len(nodes) < 100:
        for i in range(len(nodes)):
            ax.text(x[i], y[i], str(i), color='black', fontsize=6, ha='center', va='center', zorder=10)

    plot_line(ax, x, y, p_edges, "Periodic Boundaries", "dodgerblue")
    plot_line(ax, x, y, w_edges, "Wall Edges", "crimson")
    plot_line_label(ax, x, y, edges)

    ax.set_title("Unstructured Mesh & Edge IDs", pad=15, fontsize=14)
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.axis('equal')
    ax.grid(True, linestyle='--', alpha=0.5)

    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
    plt.tight_layout()

    plt.savefig(figName, dpi=300, bbox_inches='tight')
    print(f"已成功將網格圖儲存為 {figName}")


if __name__ == "__main__":
    dir_name = "msh"
    msh_file = "periodic.msh"
    nodes_file = f"{dir_name}/nodes_coordinates.txt"
    edges_file = f"{dir_name}/edges_node.txt"
    triangles_file = f"{dir_name}/triangles_nodes.txt"
    edge_pairs_file = f"{dir_name}/edge_index_pairs.txt"
    wall_file = f"{dir_name}/wall_edge_index.txt"
    figName = f"{dir_name}/mesh_plot.png"

    mesh = meshio.read(msh_file)
    raw_nodes = mesh.points[:, :2].astype(np.float64)
    line_blocks = [c.data for c in mesh.cells if c.type == "line"]
    raw_edges = np.vstack(line_blocks).astype(np.int32) if line_blocks else np.empty((0, 2), dtype=np.int32)
    raw_line_tags = extract_raw_line_tags(mesh)
    tri_blocks = [c.data for c in mesh.cells if c.type == "triangle"]
    raw_triangles = np.vstack(tri_blocks).astype(np.int32) if tri_blocks else np.empty((0, 3), dtype=np.int32)

    nodes, edges, triangles, line_tags = prune_orphan_nodes(
        raw_nodes, raw_edges, raw_triangles, raw_line_tags
    )
    auto_save_txt(nodes, "nodes", nodes_file)
    auto_save_txt(edges, "edges", edges_file)
    auto_save_txt(triangles, "triangles", triangles_file)

    periodic_edges, periodic_global_idx = get_edge_type(mesh, edges, 2, line_tags=line_tags)
    periodic_edge_pairs_to_file(mesh, nodes, periodic_edges, periodic_global_idx, edge_pairs_file)

    wall_edges, wall_global_idx = wall_edges_index_to_file(mesh, edges, wall_file, line_tags=line_tags)

    plot_mesh(nodes, triangles, edges, figName, p_edges=periodic_edges, w_edges=wall_edges)
