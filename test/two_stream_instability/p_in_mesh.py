from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np


def read_points(points_path):
  """讀取點座標檔案 X (K, 2) -> x, y。"""
  pts = np.atleast_2d(np.loadtxt(points_path, dtype=np.float64))
  return pts[:, :2]


def plot_point_density_heatmap(
    figName,
    xedges,
    yedges,
    counts,
    vmin=0.0,
    vmax=None,
    figdpi=300,
):
  """統計每個 2D 格子內的點數，並在對應格子面積上塗色。"""
  nx = len(xedges) - 1
  ny = len(yedges) - 1

  # pcolormesh 預期 array shape 為 (ny, nx)，因此需轉置 (.T)
  grid_counts = np.asarray(counts, dtype=np.float64).T

  if vmax is None:
    vmax = float(grid_counts.max()) if grid_counts.size > 0 else 1.0

  norm = Normalize(vmin=vmin, vmax=vmax)

  fig, ax = plt.subplots(figsize=(7, 5.5), dpi=figdpi)
  mesh = ax.pcolormesh(
      xedges,
      yedges,
      grid_counts,
      cmap="inferno",
      norm=norm,
      shading="flat",
  )

  fig.colorbar(
      mesh,
      ax=ax,
      label="Point Count per Bin",
  )
  ax.set_xlabel("x")
  ax.set_ylabel("y")
  ax.set_title(f"Point Count Heat Map ({nx}x{ny} bins)")
  ax.set_aspect("equal")
  plt.tight_layout()
  plt.savefig(figName)
  plt.close(fig)


if __name__ == "__main__":
  pts = read_points("output/X_100.txt")
  pts = np.asarray(pts, dtype=np.float64)

  nx = 200
  ny = 200
  x_range = (0.0, 100)
  y_range = (0.0, 100)
  counts, xedges, yedges = np.histogram2d(
      pts[:, 0],
      pts[:, 1],
      bins=[nx, ny],
      range=[x_range, y_range],
  )

  plot_point_density_heatmap(
      figName="point_density.png",
      xedges=xedges,
      yedges=yedges,
      counts=counts,
      vmin=0.0,
      vmax=None,  # 跨多步數比較時可改成固定數值，例如 50.0
  )