import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
import numpy as np


def read_nodes(nodes_path):
  # 1. 讀取節點座標 (N, 2) -> 回傳 shape (N, 2) 陣列
  nodes = np.atleast_2d(np.loadtxt(nodes_path, dtype=np.float64))
  return nodes[:, :2]


def read_triangles(triangles_path):
  # 2. 讀取三角形頂點索引 (M, 3)
  tris_raw = np.atleast_2d(np.loadtxt(triangles_path, dtype=np.int64))
  cols = [0, 1, 2]
  return tris_raw[:, cols]


def read_E(E_path):
  # 3. 讀取電場資料 (Ex, Ey) 並計算大小
  E = np.atleast_2d(np.loadtxt(E_path, dtype=np.float64))
  Ex, Ey = E[:, 0], E[:, 1]
  E_mag = np.hypot(Ex, Ey)
  return Ex, Ey, E_mag


def data_in_cell(
    nodes, tris, E_mag, figName, vmin=0.0, vmax=30.0, figdpi=300
):
    nodes = np.asarray(nodes, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    E_mag = np.asarray(E_mag, dtype=np.float64)

    if len(E_mag) != len(tris):
        raise ValueError(
        f"error: E_mag 長度 ({len(E_mag)}) 與三角形數量 ({len(tris)}) 不一致"
    )

    # 展開成每個三角形的三組 (x, y) 座標 -> shape (M, 3, 2)
    verts = np.stack([nodes[tris[:, k]] for k in range(3)], axis=1)
    norm = Normalize(vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=figdpi)
    poly = PolyCollection(
        verts,
        array=E_mag,
        cmap="inferno",
        norm=norm,
        edgecolors="none",
    )
    ax.add_collection(poly)
    ax.autoscale_view()

    fig.colorbar(
      poly,
      ax=ax,
      label=r"$|\mathbf{E}| = \sqrt{E_x^2 + E_y^2}$",
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Triangular Mesh Heat Map (Expanded Polygons)")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(figName)
    plt.close(fig)


if __name__ == "__main__":
    nodes = read_nodes("output/nodes_reordered.txt")
    tris = read_triangles("output/triangles_reordered.txt")
    Ex, Ey, E_mag = read_E("output/cell_E_900.txt")
    figName = "cell_E_900.png"
    data_in_cell(nodes, tris, E_mag, figName)