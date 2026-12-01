import glob
import os
import re
import numpy as np


def extract_step(filename):
    match = re.search(r'_(\d+)\.txt$', filename)
    return int(match.group(1)) if match else -1


def get_density_files(output_dir="output"):
    density_files = sorted(
        glob.glob(os.path.join(output_dir, "rho_*.txt")),
        key=extract_step
    )
    if not density_files:
        print(f"Error: 在 {output_dir}/ 中找不到任何 rho_*.txt 檔案！")
        exit(1)
    return density_files


def build_periodic_uf(num_nodes, nodes, edges, edge_pairs):
    parent = np.arange(num_nodes, dtype=np.int64)

    def uf_find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def uf_unite(a, b):
        ra, rb = uf_find(a), uf_find(b)
        if ra != rb:
            parent[rb] = ra

    for e0_idx, e1_idx in edge_pairs:
        if e0_idx >= len(edges) or e1_idx >= len(edges):
            continue
        e0_n0, e0_n1 = int(edges[e0_idx, 0]), int(edges[e0_idx, 1])
        e1_n0, e1_n1 = int(edges[e1_idx, 0]), int(edges[e1_idx, 1])

        v0 = nodes[e0_n1] - nodes[e0_n0]
        v1 = nodes[e1_n1] - nodes[e1_n0]
        if np.dot(v0, v1) < 0.0:
            e1_n0, e1_n1 = e1_n1, e1_n0

        if e0_n0 < num_nodes and e1_n0 < num_nodes:
            uf_unite(e0_n0, e1_n0)
        if e0_n1 < num_nodes and e1_n1 < num_nodes:
            uf_unite(e0_n1, e1_n1)

    return uf_find


def replay_move_fixed_nodes_to_end(nodes, edges, edge_pairs, fixed_node_ids):
    """精確重現 C++ move_fixed_nodes_to_end() 的節點交換順序。"""
    nodes = nodes.copy()
    edges = edges.copy()
    num_nodes = len(nodes)

    if num_nodes == 0 or len(fixed_node_ids) == 0:
        return nodes, edges

    fixed_set = set(int(i) for i in fixed_node_ids if 0 <= int(i) < num_nodes)
    if not fixed_set:
        return nodes, edges

    # 若固定節點屬於週期邊界（如角落點），自動將其週期夥伴節點一併納入固定清單
    if len(edge_pairs) > 0:
        uf_find = build_periodic_uf(num_nodes, nodes, edges, edge_pairs)
        fixed_roots = {uf_find(i) for i in fixed_set}
        for node_id in range(num_nodes):
            if uf_find(node_id) in fixed_roots:
                fixed_set.add(node_id)

    # 與 C++ 一致：依原始節點索引由大到小排序，依序與尾端節點交換
    sorted_fixed = sorted(fixed_set, reverse=True)
    last_node_id = num_nodes - 1
    for node_id in sorted_fixed:
        if node_id != last_node_id:
            nodes[[node_id, last_node_id]] = nodes[[last_node_id, node_id]]
            mask_a = (edges == node_id)
            mask_b = (edges == last_node_id)
            edges[mask_a] = last_node_id
            edges[mask_b] = node_id
        if last_node_id == 0:
            break
        last_node_id -= 1

    return nodes, edges


def get_slave_nodes(
    nodes_file="msh/nodes_coordinates.txt",
    edges_file="msh/edges_node.txt",
    edge_pairs_file="msh/edge_index_pairs.txt",
    wall_edges_file="msh/wall_edge_index.txt",
    apply_wall_fixed_reorder=True
):
    """
    重現 C++ 固定邊界節點搬移後的索引順序，並以 Union-Find 找出每個週期等價群組中
    重複計算的從屬節點 (每組保留 1 個 Master，扣除其餘 |G| - 1 個 Slave)。
    """
    try:
        nodes = np.loadtxt(nodes_file, dtype=np.float64)
        if nodes.ndim == 1 and len(nodes) > 0:
            nodes = nodes.reshape(-1, 2)

        edges = np.loadtxt(edges_file, dtype=np.int64)
        if edges.ndim == 1 and len(edges) > 0:
            edges = edges.reshape(-1, 2)

        edge_pairs = np.loadtxt(edge_pairs_file, dtype=np.int64)
        if edge_pairs.size == 0:
            return set()
        edge_pairs = edge_pairs.reshape(-1, 2)

        if apply_wall_fixed_reorder and wall_edges_file and os.path.exists(wall_edges_file):
            wall_edges = np.atleast_1d(np.loadtxt(wall_edges_file, dtype=np.int64)).ravel()
            if len(wall_edges) > 0:
                fixed_node_ids = np.unique(edges[wall_edges])
                nodes, edges = replay_move_fixed_nodes_to_end(nodes, edges, edge_pairs, fixed_node_ids)

        num_nodes = len(nodes)
        uf_find = build_periodic_uf(num_nodes, nodes, edges, edge_pairs)

        periodic_Vertices = np.unique(edges[edge_pairs.ravel()])
        groups = {}
        for v in periodic_Vertices:
            v = int(v)
            if 0 <= v < num_nodes:
                r = uf_find(v)
                groups.setdefault(r, []).append(v)

        slave_nodes_set = set()
        for members in groups.values():
            if len(members) > 1:
                # 依座標排序：保留座標最小者為 Master，其餘 |G| - 1 個鏡像節點列為 Slave
                members_sorted = sorted(members, key=lambda idx: (nodes[idx, 0], nodes[idx, 1], idx))
                slave_nodes_set.update(members_sorted[1:])

        return slave_nodes_set
    except Exception as e:
        print(f"[Warning] 無法自動讀取網格邊界檔案來過濾 slave 節點 ({e})，將計算完整節點總和。")
        return set()


def print_N_step(N, density_files, slave_nodes):
    all_adjusted_sums = []

    for f in density_files[:N]:
        step = extract_step(f)
        rho = np.loadtxt(f)

        total_charge = np.sum(rho)
        slave_charge = sum(rho[n] for n in slave_nodes if n < len(rho))
        adjusted_charge = total_charge - slave_charge

        all_adjusted_sums.append(adjusted_charge)
        print(f"  Step {step:5d} ({os.path.basename(f)}): 原始總和 = {total_charge:.6f}, 扣除 Slave 後調整總和 = {adjusted_charge:.6f}")

    print(f"\n--- 前 {min(N, len(density_files))} 個時間步的調整總電荷 ---")
    return all_adjusted_sums


def all_sums(density_files, slave_nodes):
    sums = []
    for f in density_files:
        rho = np.loadtxt(f)
        total_charge = np.sum(rho)
        slave_charge = sum(rho[n] for n in slave_nodes if n < len(rho))
        sums.append(total_charge - slave_charge)
    return sums


if __name__ == '__main__':
    output_dir = "output"
    density_files = get_density_files(output_dir)

    node_file = "msh/nodes_coordinates.txt"
    edges_file = "msh/edges_node.txt"
    edge_pairs_file = "msh/edge_index_pairs.txt"
    wall_edges_file = "msh/wall_edge_index.txt"

    slave_nodes = get_slave_nodes(node_file, edges_file, edge_pairs_file, wall_edges_file)
    print(f"自動識別出 {len(slave_nodes)} 個重排後之週期邊界從屬節點 (Slave nodes) 將在總和計算時扣除。")
    print(f"共找到 {len(density_files)} 個 rho 輸出檔，開始檢查扣除重複邊界後的電荷守恆：")

    print_N_step(10, density_files, slave_nodes)
    all_sums_values = all_sums(density_files, slave_nodes)

    print("\n--- Weight (電荷分配) 經週期邊界調整後的統計摘要 ---")
    print(f"最小調整總電荷: {np.min(all_sums_values):.6f}")
    print(f"最大調整總電荷: {np.max(all_sums_values):.6f}")
    print(f"平均調整總電荷: {np.mean(all_sums_values):.6f}")
