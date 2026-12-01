import numpy as np

def plot_png(t, V_sq, X_sq, figName):
    import matplotlib.pyplot as plt

    total = V_sq + X_sq

    plt.figure(figsize=(10, 4))
    plt.plot(t, total, label="Total", color='blue')
    plt.plot(t, V_sq,  label="Kinetic", color='green')
    plt.plot(t, X_sq,  label="Potential", color='purple')
    
    plt.title("Energy Conservation")
    plt.xlabel("Time")
    plt.ylabel("Energy")
    plt.grid(True)
    plt.legend()
    plt.savefig(figName)
    plt.close()

    print(f"Energy conservation plot saved as {figName}")

def calculate_energy(X, V):
    X = X.astype(np.float64)
    V = V.astype(np.float64)
    
    kinetic = 0.5 * np.sum(V**2)
    
    # A = f(X_in) = 0.5 * (0 - X)
    k = 0.5
    potential = 0.5 * k * np.sum(X**2)

    return kinetic, potential
   
def energy_conservation(x_files, v_files, steps, dt, output_dir):
    print(f"Running energy conservation test with dt={dt}")

    V_sq = []
    X_sq = []
 
    for i in range(len(x_files)):
        X = np.loadtxt(x_files[i])
        
        # Leapfrog Velocity Interpolation (Sync V to integer steps)
        if i == 0:
            V_half = np.loadtxt(v_files[i])
            A = -0.5 * X  # Acceleration at step 0
            V = V_half - 0.5 * dt * A
        else:
            V_prev = np.loadtxt(v_files[i-1])
            V_curr = np.loadtxt(v_files[i])
            V = (V_prev + V_curr) / 2.0
            
        k_e, p_e = calculate_energy(X, V)
        len_V = len(V)
        V_sq.append(k_e/len_V)
        X_sq.append(p_e/len_V)
        
    t = np.array(steps) * dt
    
    plot_png(t, np.array(V_sq), np.array(X_sq), f"{output_dir}_fig/energy_conservation.png")
    
    return
