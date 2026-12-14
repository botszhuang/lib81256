import os

import numpy as np
import matplotlib.pyplot as plt

def get_x_v_limits(x, vx):
    x_min = float(x.min())
    x_max = float(x.max())
    v_max = max(float(np.abs(vx).max()) * 1.05, 1e-12)
    v_min = -v_max
    lx = x_max - x_min
    return x_min, x_max, v_min, v_max, lx

def get_X_and_V(STEP):
    X = np.loadtxt(f"output/X_{STEP}.txt", dtype=np.float64).reshape(-1, 2)
    V = np.loadtxt(f"output/V_{STEP}.txt", dtype=np.float64).reshape(-1, 2)
    return X, V

def plot_cat_eye(
    x,
    vx,
    x_min = None, x_max = None,
    v_min = None, v_max = None,
    lx = None,
    bins=(360, 240),
    center=True,
    gamma=0.6,
    cmap="inferno",
    save_path="cat_eye.png",
):
    """輸入粒子座標 x 與速度 vx，繪製單張 x - vx 相空間貓眼圖。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    vx = np.asarray(vx, dtype=np.float64).ravel()
   
    if None in (x_min, x_max, v_min, v_max):
        x_min, x_max, v_min, v_max, lx = get_x_v_limits(x, vx)

    if center and lx > 0.0:
        # 平移半個週期 (+0.5 * Lx)，將跨在左右週期邊界的貓眼瞳孔置中
        x = x_min + np.mod(x - x_min + 0.5 * lx, lx)
    
    hist, x_edges, v_edges = np.histogram2d(
        x,
        vx,
        bins=bins,
        range=[[x_min, x_max], [v_min, v_max]],
    )

    figSizeX = 7.2
    figSizeY = 4.8
    figDpi = 300

    fig, ax = plt.subplots(figsize=(figSizeX, figSizeY), dpi=figDpi)
    im = ax.pcolormesh(
        x_edges,
        v_edges,
        (hist.T) ** gamma,
        cmap=cmap,
        shading="flat",
        vmin=0,
        vmax=v_max,
        rasterized=True, # Keeps text/axes as vector, avoids 86,400 SVG polygons
    )
    fig.colorbar(im, ax=ax, pad=0.02, label=f"Density $f(x, v_x)^{{{gamma}}}$")
    ax.set_xlabel("$X$")
    ax.set_ylabel("$v_x$")
    ax.set_title("Two Stream Instability ($x$ - $v_x$)")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=figDpi)
    return fig, ax

def animate_cat_eye(dir="fig"):

    import subprocess

    framerate = 5
    last_step = 1500
    X, V = get_X_and_V(last_step)
    zx_min, zx_max, vz_min, vz_max, lx = get_x_v_limits(X[:, 0], V[:, 0])

    os.makedirs(dir, exist_ok=True)
    i = 0    
    for STEP in range(0, last_step + 1, 30):
        X, V = get_X_and_V(STEP)
        fig,_ = plot_cat_eye(X[:, 0], V[:, 0], 
                     x_min=zx_min, x_max=zx_max, 
                     v_min=vz_min, v_max=vz_max, 
                     lx=lx, 
                     save_path=f"{dir}/cat_eye_{i}.svg")
        i += 1
        plt.close(fig)

    # output video using ffmpeg
    subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", f"{framerate}",
                "-width", "1440",
                "-height", "960",
                "-i", f"{dir}/cat_eye_%d.svg",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                f"{dir}/cat_eye.mp4",
            ],
            check=True,
        )

def plot_a_figure(STEP=900):
    #STEP = 900  # 對應 omega_p * t = 18.0 (DT = 0.02)
    X, V = get_X_and_V(STEP)
    plot_cat_eye(X[:, 0], V[:, 0], save_path=f"cat_eye_{STEP}.png")
    plt.show()
    
if __name__ == "__main__":
  
    STEP = 1200  # 對應 omega_p * t = 18.0 (DT = 0.02)
    plot_a_figure(STEP=STEP)
    animate_cat_eye()


  
