import numpy as np


def check_points_in_mesh(pts, nodes, triangles, eps=1e-9, grid_res=64):
  """使用 2D 空間分桶檢查點集 pts 是否落在網格內（不繪圖）。"""
  pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
  nodes = np.asarray(nodes, dtype=np.float64)
  triangles = np.asarray(triangles, dtype=np.int64)

  max_idx = triangles.max()
  assert max_idx < len(
      nodes
  ), f"Triangle index {max_idx} out of range for {len(nodes)} nodes"

  xmin, ymin = nodes[:, 0].min(), nodes[:, 1].min()
  xmax, ymax = nodes[:, 0].max(), nodes[:, 1].max()
  dx = max(xmax - xmin, 1e-12)
  dy = max(ymax - ymin, 1e-12)

  in_bbox = (
      (pts[:, 0] >= xmin)
      & (pts[:, 0] <= xmax)
      & (pts[:, 1] >= ymin)
      & (pts[:, 1] <= ymax)
  )

  # 統一三角形頂點為逆時針方向 (CCW)
  A = nodes[triangles[:, 0]]
  B = nodes[triangles[:, 1]]
  C = nodes[triangles[:, 2]]
  cross_abc = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (
      B[:, 1] - A[:, 1]
  ) * (C[:, 0] - A[:, 0])
  ccw = cross_abc >= 0
  B_ccw = np.where(ccw[:, None], B, C)
  C_ccw = np.where(ccw[:, None], C, B)

  # 建立 2D 空間分桶
  tri_xmin = np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0])
  tri_xmax = np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0])
  tri_ymin = np.minimum(np.minimum(A[:, 1], B[:, 1]), C[:, 1])
  tri_ymax = np.maximum(np.maximum(A[:, 1], B[:, 1]), C[:, 1])

  ix0 = np.clip(
      ((tri_xmin - xmin) / dx * grid_res).astype(np.int64), 0, grid_res - 1
  )
  ix1 = np.clip(
      ((tri_xmax - xmin) / dx * grid_res).astype(np.int64), 0, grid_res - 1
  )
  iy0 = np.clip(
      ((tri_ymin - ymin) / dy * grid_res).astype(np.int64), 0, grid_res - 1
  )
  iy1 = np.clip(
      ((tri_ymax - ymin) / dy * grid_res).astype(np.int64), 0, grid_res - 1
  )

  bins = [[[] for _ in range(grid_res)] for _ in range(grid_res)]
  for t_idx in range(len(triangles)):
    for gx in range(ix0[t_idx], ix1[t_idx] + 1):
      for gy in range(iy0[t_idx], iy1[t_idx] + 1):
        bins[gx][gy].append(t_idx)

  bin_arrays = [
      [np.asarray(bins[gx][gy], dtype=np.int64) for gy in range(grid_res)]
      for gx in range(grid_res)
  ]

  inside = np.zeros(len(pts), dtype=bool)
  for idx in np.where(in_bbox)[0]:
    px, py = pts[idx]
    gx = min(max(int((px - xmin) / dx * grid_res), 0), grid_res - 1)
    gy = min(max(int((py - ymin) / dy * grid_res), 0), grid_res - 1)
    cand = bin_arrays[gx][gy]
    if len(cand) == 0:
      continue

    a = A[cand]
    b = B_ccw[cand]
    c = C_ccw[cand]
    c1 = (b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        px - a[:, 0]
    )
    c2 = (c[:, 0] - b[:, 0]) * (py - b[:, 1]) - (c[:, 1] - b[:, 1]) * (
        px - b[:, 0]
    )
    c3 = (a[:, 0] - c[:, 0]) * (py - c[:, 1]) - (a[:, 1] - c[:, 1]) * (
        px - c[:, 0]
    )
    if np.any((c1 >= -eps) & (c2 >= -eps) & (c3 >= -eps)):
      inside[idx] = True

  outside_pts = pts[~inside]
  print(
      f"Total: {len(pts)} | Inside: {inside.sum()} | Outside:"
      f" {len(outside_pts)}"
  )
  if len(outside_pts) > 0:
    print("First 10 outside points:\n", outside_pts[:10])

  return inside, outside_pts


if __name__ == "__main__":
  nodes_path = "output/nodes_reordered.txt"
  triangles_path = "output/triangles_reordered.txt"
  eps = 1e-9

  fName = "output/X_750.txt"
  print(f"----- {fName} -----")
  pts = np.loadtxt(fName)
  pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
  nodes = np.loadtxt(nodes_path)
  triangles = np.loadtxt(triangles_path, dtype=np.int64)

  inside, outside_pts = check_points_in_mesh(
      pts, nodes=nodes, triangles=triangles, eps=eps
  )
