import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation 
from scipy.special import j1

num_particles = 10

# Parameters 
L = 20
T = 20
nx = 4001      
dx = 2 * L / (nx - 1) 
dt = 0.5 * dx  
nt = int(T / dt)
C2 = (dt / dx)**2

mu = 1
a_arr = np.zeros(num_particles)
a_arr[:] = 2
m = 1           
sigma_src = 0.2   

x = np.linspace(-L, L, nx)
t_arr = np.linspace(0, T, nt)

# dynamic arrays that contains arrays
z_arr = np.zeros((num_particles, nt)) #position
zd_arr = np.zeros((num_particles, nt)) #velocity
p_arr = np.zeros((num_particles, nt))  #momentum
f_arr = np.zeros((num_particles, nt))  #forces

# set start location 
z_arr[:,0] = np.linspace(-L/2,L/2,num_particles)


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

# field initization]
u_prev, u_curr, u_next = np.zeros(nx), np.zeros(nx), np.zeros(nx)
S_total = np.zeros(nx)
U_0 = np.zeros(nx)

for i in range(num_particles):
    U_0+=(a_arr[i] / (2 * mu)) * np.exp(-mu * np.abs(x - z_arr[i][0])) 

u_curr[:] = U_0[:]

frame_step = max(1, nt // 200) 
history_u = [u_curr.copy()]
times_anim = [0.0]

print("Simulating... Started from defined trajectories, updating dynamically.")
for n in range(nt-1):
    
    for i in range(num_particles):
        S_total+=source(x, z_arr[i][n], zd_arr[i][n], a_arr[i])
    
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
    S_total = np.zeros(nx)

    for i in range(num_particles): 
        f_arr[i][n] = calculate_force(n, t_arr[n+1], z_arr[i][n], zd_arr[i][n], z_arr[i], zd_arr[i], u_next, a_arr[i])

        p_arr[i][n+1] = p_arr[i][n] + dt*f_arr[i][n]
        p_over_m = p_arr[i][n+1] / m 
        zd_arr[i][n+1] = p_over_m / np.sqrt(np.maximum(0.0, 1.0 + p_over_m**2))
        z_arr[i][n+1] = z_arr[i][n]+dt*zd_arr[i][n+1]

    distances = z_arr[1:, n+1] - z_arr[:-1, n+1]

    if np.any(distances <= 0): 
        u_prev[:], u_curr[:] = u_curr[:], u_next[:] 
        if times_anim[-1] != t_arr[n+1]:
            history_u.append(u_curr.copy())
            times_anim.append(t_arr[n+1])
            
        # Truncate arrays to clean up remaining unused zero slots
        t_arr = t_arr[:n+2]
        z_arr = z_arr[:, :n+2]
        zd_arr = zd_arr[:, :n+2]
        f_arr = f_arr[:, :n+2]
        break
    
    u_prev[:], u_curr[:] = u_curr[:], u_next[:]

    if n % frame_step == 0:
        history_u.append(u_curr.copy())
        times_anim.append(t_arr[n+1])

for i in range(num_particles): 
        f_arr[i][-1] = calculate_force(n, t_arr[-1], z_arr[i][-1], zd_arr[i][-1], z_arr[i], zd_arr[i], u_next, a_arr[i])

print("Simulation complete.")


fig_ani, ax_ani = plt.subplots(figsize=(10, 6))
ax_ani.set_xlim(-L,L)
ax_ani.set_ylim(-5,5)   
ax_ani.set_xlabel('$x^1$')
ax_ani.set_ylabel('$u(x^0, x^1)$')
ax_ani.set_title('1D Klein-Gordon Interacting Charges')
ax_ani.grid(True, linestyle='--', alpha=0.6)

line, = ax_ani.plot([], [], lw=2, color='royalblue', label='Total Scalar Field $u$')
marker, = ax_ani.plot([], [], 'go', markersize=6, label='Particles')
time_text = ax_ani.text(0.02, 0.95, '', transform=ax_ani.transAxes, fontsize=12)
ax_ani.legend(loc='upper right')

def init():
    line.set_data([], [])
    marker.set_data([], [])
    time_text.set_text('')
    return line, marker, time_text

def animate(i):
    u_current = history_u[i]
    t_current = times_anim[i]

    line.set_data(x, u_current)
    
    idx_t_nearest = np.argmin(np.abs(t_arr - t_current))
    z_pos = np.zeros(num_particles)
    u_pos = np.zeros(num_particles)

    z_pos = z_arr[:, idx_t_nearest]
    u_pos = np.interp(z_pos, x, u_current)

    marker.set_data(z_pos, u_pos)
    time_text.set_text(f'Time: {t_current:.2f}')
    return line, marker, time_text

ani = FuncAnimation(fig_ani, animate, frames=len(history_u), init_func=init, blit=True, interval=60)
plt.tight_layout()
plt.show()


    


