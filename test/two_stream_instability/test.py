"""2D 無磁化靜電雙流不穩定性 (Two-Stream Instability) FEM-PIC 模擬腳本"""

import numpy as np

# ----- GPU & I/O config -----
SM_VERSION = "sm_120"
LIBDEVICE_PATH = "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"
MSH_DIR = "msh"
OUTPUT_DIR = "output"

# ----- Simulation scale (正規化: omega_p = 1, q/m = 1, eps_0 = 1) -----
PARTICLE_N = 250 * 250 * 20  # 必須為偶數 (正反兩束各半)
DIM = 2
DT = 0.02
LOOP_N = 1500
PRINT_INTERVAL = 30

# ----- Two-Stream physical parameters -----
TARGET_OMEGA_P = 1.0
TS_MODE_M = 1
TS_PERTURB_AMP = 0.01
TS_VTH_RATIO = 0.08          # v_th / v_drift

# ----- Jacobi solver parameters -----
JACOBI_OMEGA = 0.8
JACOBI_REL_TOL = 5e-4
MAX_JACOBI_ITER = int(5e5)
JACOBI_CHECK_INTERVAL = 50


def load_array(fname, dtype=np.float64, ndmin=1):
    arr = np.loadtxt(fname, dtype=np.float64, ndmin=ndmin)
    if arr.size == 0:
        return np.empty((0, 2) if ndmin == 2 else (0,), dtype=dtype)
    return np.ascontiguousarray(arr, dtype=dtype)


# ----- Global mesh arrays -----
nodes          = load_array(f"{MSH_DIR}/nodes_coordinates.txt", np.float64, ndmin=2)
edges          = load_array(f"{MSH_DIR}/edges_node.txt"       , np.uint64, ndmin=2)
periodic_pairs = load_array(f"{MSH_DIR}/edge_index_pairs.txt" , np.uint64, ndmin=2)
wall_edges     = load_array(f"{MSH_DIR}/wall_edge_index.txt"  , np.uint64, ndmin=1).ravel()
triangles      = load_array(f"{MSH_DIR}/triangles_nodes.txt"  , np.uint64, ndmin=2)

# ----- Global geometry, beam kinematics & solver parameters -----
x_min, y_min = nodes.min(axis=0)
x_max, y_max = nodes.max(axis=0)
lx = float(x_max - x_min)
ly = float(y_max - y_min)
area = lx * ly
nodal_area = area / float(len(nodes))

q_val = (TARGET_OMEGA_P ** 2) * area / float(PARTICLE_N)
m_val = q_val

kx = 2.0 * np.pi * float(TS_MODE_M) / lx
v_drift = np.sqrt(3.0 / 8.0) * TARGET_OMEGA_P / kx
vx_th = TS_VTH_RATIO * v_drift
vy_th = TS_VTH_RATIO * v_drift
lambda_d = vx_th / TARGET_OMEGA_P

omega_b = TARGET_OMEGA_P / np.sqrt(2.0)
xi2 = (kx * v_drift / omega_b) ** 2
eta2 = 3.0 * (kx * vx_th / omega_b) ** 2
gamma_cold = float(omega_b * np.sqrt(max(0.0, np.sqrt(1.0 + 4.0 * xi2) - (1.0 + xi2))))
gamma_th = float(
    omega_b * np.sqrt(max(0.0, np.sqrt(1.0 + 4.0 * xi2 * (1.0 + eta2)) - (1.0 + xi2 + eta2)))
)

wp2 = TARGET_OMEGA_P ** 2
res_signal = JACOBI_REL_TOL * TS_PERTURB_AMP * wp2 * nodal_area
res_floor = 50.0 * float(np.finfo(nodes.dtype).eps) * max(wp2 * nodal_area, wp2 / (kx ** 2))
jacobi_max_res = max(res_signal, res_floor)


# ----- Particle & reference potential initialization -----
def ion_position(seed=42):
    assert PARTICLE_N % 2 == 0, "PARTICLE_N must be even."
    half = PARTICLE_N // 2
    rng = np.random.default_rng(seed)

    x_base = rng.uniform(x_min, x_min + lx, size=half)
    dx = (TS_PERTURB_AMP / kx) * np.sin(kx * (x_base - x_min))
    px_half = x_min + np.mod((x_base - x_min) + dx, lx)

    eps_y = 1e-5 * ly
    py_half = rng.uniform(y_min + eps_y, y_min + ly - eps_y, size=half)

    X = np.column_stack([
        np.concatenate([px_half, px_half]),
        np.concatenate([py_half, py_half]),
    ]).astype(np.float64)
    return np.ascontiguousarray(X.ravel())


def ion_velocity(seed=43):
    assert PARTICLE_N % 2 == 0, "PARTICLE_N must be even."
    half = PARTICLE_N // 2
    rng = np.random.default_rng(seed)

    dvx = rng.normal(0.0, vx_th, size=half)
    dvy = rng.normal(0.0, vy_th, size=half)

    V = np.column_stack([
        np.concatenate([v_drift + dvx, -v_drift - dvx]),
        np.concatenate([dvy, -dvy]),
    ]).astype(np.float64)
    return np.ascontiguousarray(V.ravel())


def reference_potential_node():
    """於底牆駐波零電位點 x = x_min + Lx / (4*m) 鎖定單一節點 phi = 0，消除帕松常數零空間。"""
    cand = (
        np.unique(edges[wall_edges.astype(np.int64)])
        if wall_edges.size > 0
        else np.arange(1, dtype=edges.dtype)
    )
    ref_xy = nodes[cand]
    x_target = x_min + (0.25 / float(TS_MODE_M)) * lx
    pick = int(np.argmin((ref_xy[:, 0] - x_target) ** 2 + (ref_xy[:, 1] - y_min) ** 2))
    return cand[pick : pick + 1]


def run_sim():
    import lib81256 as la

    la.hello("World")
    print(f"[GPU Config] SM_VERSION = {SM_VERSION}, LIBDEVICE_PATH = {LIBDEVICE_PATH}")
    print(
        f"[Two-Stream Physics]\n"
        f"  Domain        : Lx={lx:.4f}, Ly={ly:.4f},\n"
        f"                  nodes={len(nodes)},\n"
        f"                  wall_edges={wall_edges.size}\n"
        f"  Macroparticle : q={q_val:.6e},\n"
        f"                  m={m_val:.6e},\n"
        f"                  (omega_p={TARGET_OMEGA_P:.3f})\n"
        f"  Beam          : mode_m={TS_MODE_M},\n"
        f"                  kx={kx:.5f},\n"
        f"                  v_drift={v_drift:.4f},\n"
        f"                  v_th={vx_th:.4f}\n"
        f"  Stability     : lambda_D={lambda_d:.4f},\n"
        f"                  dx_avg={np.sqrt(nodal_area):.4f},\n"
        f"                  v_drift*dt={v_drift * DT:.4f}\n"
        f"  Jacobi Solver : omega={JACOBI_OMEGA:.2f},\n"
        f"                  max_res={jacobi_max_res:.3e},\n"
        f"                  max_iter={MAX_JACOBI_ITER}\n"
        f"  Theory Target : gamma_th={gamma_th:.5f} (cold={gamma_cold:.5f},\n"
        f"                  log |E_x,m={TS_MODE_M}| slope)\n"
        f"  Output Dir    : {OUTPUT_DIR}"
    )

    sim = la.doggo_pipi()

    sim.libdevice_path = LIBDEVICE_PATH
    sim.SM_version = SM_VERSION
    sim.output_dir = OUTPUT_DIR

    sim.PRINT_Particle_X = True
    sim.PRINT_Particle_V = True
    sim.PRINT_Particle_A = False
    sim.PRINT_RHO = False
    sim.PRINT_cell_E = True
    sim.PRINT_PHI = False

    sim.max_threads_z = 32

    sim.particle_number = PARTICLE_N
    sim.dimension = DIM
    sim.X = ion_position()
    sim.V = ion_velocity()
    sim.A = np.zeros(PARTICLE_N * DIM, dtype=np.float64)
    sim.charge = np.full(PARTICLE_N, q_val, dtype=np.float64)
    sim.mass = np.full(PARTICLE_N, m_val, dtype=np.float64)
    sim.accelerate_type = "const_q_mass"

    sim.node = nodes.ravel()
    sim.node_number = len(nodes)
    sim.rho = np.zeros(sim.node_number, dtype=np.float64)

    sim.global_edge = edges.ravel()
    sim.periodic_edge_index_pairs = periodic_pairs.ravel()
    sim.rebounce_edge_index_list = wall_edges
    sim.triangle_nodes = triangles.ravel()

    sim.fixed_boudary_node_list = reference_potential_node()
    sim.phi = np.zeros(1, dtype=nodes.dtype)

    sim.dt = DT
    sim.loop_N = LOOP_N
    sim.print_interval = PRINT_INTERVAL
    sim.jacobi_omega = JACOBI_OMEGA
    sim.jacobi_max_res = jacobi_max_res
    sim.max_jacobi_iter = MAX_JACOBI_ITER
    sim.jacobi_check_interval = JACOBI_CHECK_INTERVAL

    sim.doggo_pipi_run()


if __name__ == "__main__":
    run_sim()