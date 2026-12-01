import numpy as np

def exam_dim(dim):
    if dim == 'x':
        return 0
    elif dim == 'y':
        return 1
    elif dim == 'z':
        return 2
    elif dim in [0, 1, 2]:
        return dim
    else:
        raise ValueError("Invalid dimension specified. Use 'x', 'y', 'z' or 0, 1, 2.")
    
def convergence_rate(X_dt1_file, X_dt2_file, X_dt4_file, tag1, tag2, tag3, dim, fname, target_order=2, index=0):
    print(f"Running self convergence test")

    X1 = np.loadtxt(X_dt1_file)
    X2 = np.loadtxt(X_dt2_file)
    X3 = np.loadtxt(X_dt4_file)

    dim = exam_dim(dim)

    # 計算該維度下所有粒子的均方根誤差 (RMS Error) 作為 L2 範數指標
    diff_12 = np.sqrt(np.mean((X1[:, dim] - X2[:, dim])**2))
    diff_23 = np.sqrt(np.mean((X2[:, dim] - X3[:, dim])**2))
    
    if diff_23 == 0:
        raise ValueError("Step size may be too small, reached machine precision limit.")
        
    ratio = diff_12 / diff_23

    order = 0 
    if target_order == 2:
        order = np.log2(ratio)
    else:
        raise ValueError(f"Not support {target_order} order convergence test yet. Only 2nd order is supported.")
    
    with open(fname, "w") as of:
        of.write(f"|{tag1} - {tag2}| = {diff_12:.6e}\n")
        of.write(f"|{tag2} - {tag3}| = {diff_23:.6e}\n")
        of.write(f"Error reduction ratio: {ratio:.2f}x\n")
        of.write(f"Estimated Order: {order:.2f}\n")
