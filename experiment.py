import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation 
from scipy.special import j1
from scipy.optimize import curve_fit
from scipy.stats import linregress

charge_mag_arr = np.arange(2,16)
coe2_arr = np.zeros(len(charge_mag_arr), dtype=float)
exp1 = np.zeros(len(charge_mag_arr), dtype=float)

L = 40
T = 20
nx = 4001      
dx = 2 * L / (nx - 1) 
dt = 0.5 * dx  
nt = int(T / dt)
C2 = (dt / dx)**2

mu = 1
a1 = -2
m = 1           
sigma_src = 0.2 

x = np.linspace(-L, L, nx)
t_arr = np.linspace(0, T, nt)

# Helpers
def dirac_delta_approx(x_val, x0_pos, sig):
    return (1.0 / (sig * np.sqrt(np.pi))) * np.exp(-((x_val - x0_pos) / sig)**2)

def source(x_val, z_val, zd_val, a):
    gamma_inv_sq = np.clip(1.0 - zd_val**2, 0.0, None)
    return a * np.sqrt(gamma_inv_sq) * dirac_delta_approx(x_val, z_val, sigma_src)

# --- Force Calculation ---
def calculate_force(n, t_current, z_cur, zd_cur, z_hist, zd_hist, u_field, a):
    f_0 = 0.5 * a**2 * (zd_cur)
    
    if n == 0:
        I1_2 = 0.0
    else:
        t_past = t_arr[:n+1]
        x1_past = z_hist[:n+1]
        zd_past = zd_hist[:n+1]
        
        interval_sq = (t_current - t_past)**2 - (x1_past - z_cur)**2
        sigma = mu * np.sqrt(np.maximum(0.0, interval_sq))
        
        bessel_term = np.divide(
            j1(sigma), 
            sigma, 
            out=np.full_like(sigma, 0.5), 
            where=sigma >= 1e-10
        )
        
        gamma_inv_past = np.sqrt(np.maximum(0.0, 1.0 - zd_past**2))
        integrand = (z_cur - x1_past) * gamma_inv_past * bessel_term
        
        I1_2 = (a * (mu**2) / 2.0) * np.trapezoid(integrand, t_past)

    du_dx = np.gradient(u_field, dx)
    du_dx_z = np.interp(z_cur, x, du_dx) 
    
    gamma_inv = np.sqrt(np.maximum(0.0, 1.0 - zd_cur**2))
    f_total = -f_0 + (I1_2 + du_dx_z) * (a * gamma_inv)
    
    return f_total

print("Simulating... Started from defined trajectories, updating dynamically.")
for charge in range(len(charge_mag_arr)):
    a2 = charge_mag_arr[charge]

    # Reset the time grid: an early stop in the previous run truncates t_arr and nt
    nt = int(T / dt)
    t_arr = np.linspace(0, T, nt)

    # Setting up dynamic Arrays 
    z1_arr = np.zeros(nt)  
    zd1_arr = np.zeros(nt) 
    p1_arr = np.zeros(nt)  
    forces1 = np.zeros(nt) 

    z2_arr = np.zeros(nt)  
    zd2_arr = np.zeros(nt) 
    p2_arr = np.zeros(nt)  
    forces2 = np.zeros(nt) 

    # Set starting location and conditions
    z1_arr[0] = -2.0
    zd1_arr[0] = 0.0
    p1_arr[0] = 0.0

    z2_arr[0] = 2.0
    zd2_arr[0] = 0.0
    p2_arr[0] = 0.0

    # --- Field Initialization ---
    u_prev, u_curr, u_next = np.zeros(nx), np.zeros(nx), np.zeros(nx)

    U0_1 = (a1 / (2 * mu)) * np.exp(-mu * np.abs(x - z1_arr[0])) 
    U0_2 = (a2 / (2 * mu)) * np.exp(-mu * np.abs(x - z2_arr[0])) 

    u_curr[:] = U0_1[:] + U0_2[:]

    frame_step = max(1, nt // 200) 
    history_u = [u_curr.copy()]
    times_anim = [0.0]

    # --- THE MAIN LOOP --
    for n in range(nt - 1): 

        S1 = source(x, z1_arr[n], zd1_arr[n], a1)
        S2 = source(x, z2_arr[n], zd2_arr[n], a2)
        S_total = S1 + S2
        
        if n == 0:
            ##initial time velocity of the field = 0 -> u_i^1 = u_i^-1 by central difference 
            u_next[1:-1] = (u_curr[1:-1] + 
                            0.5 * C2 * (u_curr[2:] - 2*u_curr[1:-1] + u_curr[:-2]) -
                            0.5 * (dt**2) * (mu**2) * u_curr[1:-1] +
                            0.5 * (dt**2) * S_total[1:-1])
        else:
            u_next[1:-1] = (2 * u_curr[1:-1] - u_prev[1:-1] +
                            C2 * (u_curr[2:] - 2*u_curr[1:-1] + u_curr[:-2]) -
                            (dt**2) * (mu**2) * u_curr[1:-1] +
                            (dt**2) * S_total[1:-1])
            
        u_next[0] = 0; u_next[-1] = 0

        forces1[n] = calculate_force(n, t_arr[n+1], z1_arr[n], zd1_arr[n], z1_arr, zd1_arr, u_next, a1)
        forces2[n] = calculate_force(n, t_arr[n+1], z2_arr[n], zd2_arr[n], z2_arr, zd2_arr, u_next, a2)

        # Dynamically update Z for the next step (n+1)
        p1_arr[n+1] = p1_arr[n] + dt * forces1[n]
        p_over_m1 = p1_arr[n+1] / m
        zd1_arr[n+1] = p_over_m1 / np.sqrt(np.maximum(0.0, 1.0 + p_over_m1**2))
        z1_arr[n+1] = z1_arr[n] + dt * zd1_arr[n+1]
        
        p2_arr[n+1] = p2_arr[n] + dt * forces2[n]
        p_over_m2 = p2_arr[n+1] / m
        zd2_arr[n+1] = p_over_m2 / np.sqrt(np.maximum(0.0, 1.0 + p_over_m2**2))
        z2_arr[n+1] = z2_arr[n] + dt * zd2_arr[n+1]

        # --- NEW: Early Stop Condition (Before Crossing Paths) ---
        if z1_arr[n+1] >= z2_arr[n+1]:
            print(f"\n[Early Stop] Particles are about to cross paths at t = {t_arr[n+1]:.2f}.")
            u_prev[:], u_curr[:] = u_curr[:], u_next[:]  # Keep field state aligned
            
            if times_anim[-1] != t_arr[n+1]:
                history_u.append(u_curr.copy())
                times_anim.append(t_arr[n+1])
                
            # Truncate arrays to clean up remaining unused zero slots
            t_arr = t_arr[:n+2]
            z1_arr = z1_arr[:n+2]
            zd1_arr = zd1_arr[:n+2]
            forces1 = forces1[:n+2]
            z2_arr = z2_arr[:n+2]
            zd2_arr = zd2_arr[:n+2]
            forces2 = forces2[:n+2]
            nt = n + 2
            break

        u_prev[:], u_curr[:] = u_curr[:], u_next[:]

        if n % frame_step == 0:
            history_u.append(u_curr.copy())
            times_anim.append(t_arr[n+1])

    forces1[-1] = calculate_force(nt-1, t_arr[-1], z1_arr[-1], zd1_arr[-1], z1_arr, zd1_arr, u_curr, a1)
    forces2[-1] = calculate_force(nt-1, t_arr[-1], z2_arr[-1], zd2_arr[-1], z2_arr, zd2_arr, u_curr, a2)


    time_first_kick_arrive = t_arr[np.argmax(np.abs(forces1))]
    closest_idx_beforeKick = np.argmin(np.abs(t_arr-(time_first_kick_arrive-0.1)))
    closest_idx_afterKick = np.argmin(np.abs(t_arr-(time_first_kick_arrive+2)))
    t_kick_before = t_arr[closest_idx_beforeKick-1]
    t_kick_after = t_arr[closest_idx_afterKick]

    def model_func_1(x,a,p):
        return a*(x**p)-2

    optimized_para, *_ = curve_fit(model_func_1, t_arr[:closest_idx_beforeKick], z1_arr[:closest_idx_beforeKick])
    coe1, p1 = optimized_para
    exp1[charge] = p1

    def model_func_3(x,a,p): 
        return a*((x-t_kick_after)**p)+z1_arr[closest_idx_afterKick]

    optimized_para, *_ = curve_fit(model_func_3, t_arr[closest_idx_afterKick:], z1_arr[closest_idx_afterKick:])
    coe2, p2 = optimized_para
    coe2_arr[charge] = coe2

print("Simulation complete.")
stats = linregress(charge_mag_arr, coe2_arr)
# Access the slope parameter
print(f"Slope: {stats.slope:.3f}")
fig, (ax1) = plt.subplots(1, figsize=(12, 5))
ax1.plot(charge_mag_arr, coe2_arr, color='blue', label='charge v.s post-kick coefficient')
ax1.set_xlabel('Charge Magnitude')
ax1.set_ylabel('Post-Kick Coefficient')
plt.legend()
plt.show()