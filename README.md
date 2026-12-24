# 1D Klein–Gordon Charges: Self-Consistent Field–Particle Simulations

Numerical experiments on point charges coupled to a massive scalar field (the Klein–Gordon field) in 1+1 dimensions. Each script evolves the field on a grid and moves the particles with the force the field exerts on them, including a retarded "tail" self-force. The scripts study:

- a single charge hit by incoming radiation (the "kick"),
- two interacting charges with no incoming radiation,
- how the motion scales with charge magnitude,
- many charges on a line.

Units are natural, with the speed of light $c = 1$, so every velocity satisfies $|\dot z| < 1$.

---

## The model

### Field equation

The scalar field $u(x^0, x^1)$ obeys a sourced Klein–Gordon equation:

$$
\partial_0^2 u - \partial_1^2 u + \mu^2 u = S(x^0, x^1),
\qquad
S = \sum_k a_k \sqrt{1-\dot z_k^2}\;\delta_\sigma\!\left(x^1 - z_k(x^0)\right)
$$

- $\mu$ is the field mass.
- $a_k$ is the charge of particle $k$.
- $\delta_\sigma$ is a Gaussian approximation of the Dirac delta with width `sigma_src`:
  $\delta_\sigma(x) = \frac{1}{\sigma\sqrt{\pi}} e^{-(x/\sigma)^2}$.

At $x^0 = 0$ the field starts as the static (Yukawa) profile of each charge, which solves $-u'' + \mu^2 u = a\,\delta$:

$$
U_0(x) = \frac{a}{2\mu}\, e^{-\mu |x - z(0)|}
$$

### Force on a particle

The force on a particle at $z(x^0)$ is

$$
f = -\tfrac{1}{2}a^2\,\dot z \;+\; a\sqrt{1-\dot z^2}\,\Big[\,\partial_1 u\big|_{z} + I(x^0)\Big]
$$

The terms are:

- $-\tfrac12 a^2 \dot z$: the local (massless) radiation-reaction term, `f_0` in the code.
- $\partial_1 u|_z$: the field gradient at the particle, found with `np.gradient` and interpolated to $z$.
- $I(x^0)$: the history ("tail") integral over the particle's past trajectory. It comes from the Bessel-function part of the massive retarded Green's function:

$$
I(x^0) = \frac{a\mu^2}{2}\int_0^{x^0} \big(z(x^0) - z(t)\big)\sqrt{1-\dot z(t)^2}\;\frac{J_1(s)}{s}\,dt,
\qquad
s = \mu\sqrt{(x^0-t)^2 - \big(z(x^0)-z(t)\big)^2}
$$

  The code uses the limit $J_1(s)/s \to \tfrac12$ as $s \to 0$, and computes the integral with the trapezoidal rule (`np.trapezoid`).

### Particle dynamics

The particles follow relativistic momentum dynamics with $p = m\dot z/\sqrt{1-\dot z^2}$:

$$
p^{n+1} = p^n + \Delta t\, f^n,\qquad
\dot z^{n+1} = \frac{p^{n+1}/m}{\sqrt{1+(p^{n+1}/m)^2}},\qquad
z^{n+1} = z^n + \Delta t\,\dot z^{n+1}
$$

This is semi-implicit (symplectic) Euler. The velocity update keeps $|\dot z| < 1$ automatically.

### Numerical scheme

- **Field:** second-order central differences in space and time (a leapfrog scheme) on $x \in [-L, L]$ with `nx` points.
- **Time step:** $\Delta t = 0.5\,\Delta x$, a Courant number of 0.5, which is stable for the wave equation.
- **First step:** uses the Taylor-expanded half step. Initial field velocity is zero unless a pulse velocity is given.
- **Boundaries:** Dirichlet ($u = 0$ at $x = \pm L$). Choose `L` large enough that reflections don't reach the particles within time `T`.
- **Cost:** the tail integral runs over the whole history at every step, so a run costs $O(n_t^2)$ in time.

---

## Scripts

| Script | What it simulates | Output |
|---|---|---|
| [waveWithKick.py](waveWithKick.py) | One charge at rest, hit by a Gaussian radiation pulse coming from the right. Uses a dynamic mass $m_\text{eff} = m - a\,u(z)$. | Static plots (trajectory, force vs. position, dynamic mass) saved to `1particle_trajectory.png`, plus a field animation |
| [waveSim_time_bar.py](waveSim_time_bar.py) | The same single-charge + pulse setup with constant mass, a larger domain and longer run | Interactive plot with a time slider for scrubbing through the field evolution |
| [2Charges_noRad.py](2Charges_noRad.py) | Two charges ($a_1=-2$ at $x=-2$, $a_2=+2$ at $x=+2$) interacting through the field, with no incoming pulse. Stops early if the particles are about to cross. | Trajectories, plus piecewise power-law fits $z(t) \approx A\,(t-t_0)^p + c$ before, during and after the force peak |
| [experiment.py](experiment.py) | Parameter sweep of the two-charge setup: $a_2 = 2,\dots,15$ with $a_1 = -2$ fixed. Fits the post-kick power law for each run. | Plot of the fitted post-kick coefficient vs. charge magnitude, with the linear-regression slope printed |
| [charge_vs_constant_force.py](charge_vs_constant_force.py) | Earlier version of the sweep ($a_2 = 1,\dots,10$). Fits $z_1(t) \approx \alpha t^2 + c$ by least squares, to compare with constant-force motion. | Computes the fit but prints and plots nothing yet |
| [n-particles_sim.py](n-particles_sim.py) | `num_particles` (default 10) equal charges ($a=2$), evenly spaced on $[-L/2, L/2]$. Stops when any adjacent pair crosses. | Field animation with all particles marked |

### Single charge + radiation pulse (`waveWithKick.py`, `waveSim_time_bar.py`)

These two scripts split the field into three parts, each evolved separately:

- `V`: the free incoming Gaussian pulse (`v0_amp`, `v0_sigma`, `v0_center`). Its initial velocity $\partial_0 V = \partial_1 V$ makes it travel toward $-x$, onto the particle.
- `U`: the initial static profile, evolved freely without a source.
- `u`: the total, sourced field. This is the one shown in the animations.

The force uses $\partial_1 V + \partial_1 U$ plus the tail integral, which represents the particle's own retarded field.

`waveWithKick.py` also replaces $m$ with $m_\text{eff} = m - a\,u(z)$ when converting momentum to velocity. As $m_\text{eff} \to 0$, the conversion $p/m_\text{eff}$ blows up. The default charge $a = \sqrt2 - 0.15$ is chosen to stay just below that regime.

### Key parameters (shared by all scripts)

| Name | Meaning |
|---|---|
| `L`, `T` | Half-width of the domain, total simulated time |
| `nx` | Number of grid points (`dx = 2L/(nx-1)`, `dt = dx/2`) |
| `mu` | Klein–Gordon field mass $\mu$ |
| `a`, `a1`, `a2`, `a_arr` | Particle charges |
| `m` | Particle rest mass |
| `sigma_src` | Width of the smeared delta source |
| `v0_amp`, `v0_sigma`, `v0_center` | Incoming pulse amplitude, width, starting position |

---

## Running

### Requirements

- Python 3.10+
- `numpy` ≥ 2.0 (the scripts call `np.trapezoid`, which older versions name `np.trapz`)
- `scipy` (for `scipy.special.j1`, `scipy.optimize.curve_fit`, `scipy.stats.linregress`)
- `matplotlib`
- `pillow`, only for saving GIFs (those blocks are commented out by default)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install numpy scipy matplotlib pillow
```

### Run a simulation

```bash
python waveWithKick.py
python waveSim_time_bar.py
python 2Charges_noRad.py
python experiment.py
python n-particles_sim.py
```

Each script prints `Simulating...` and then `Simulation complete.` before opening its plot windows. Runs take from tens of seconds to several minutes, depending on `nx` and `T`, because of the $O(n_t^2)$ tail integral. `experiment.py` runs 14 full simulations back to back.

To save GIFs or snapshot PNGs, uncomment the marked blocks at the end of `waveWithKick.py` or `2Charges_noRad.py`.

---

## Known issues and caveats

- **Arrays aren't reset in the parameter sweeps** (`experiment.py`, `charge_vs_constant_force.py`). When a run stops early, `t_arr` and `nt` are truncated. In `experiment.py` the shortened `t_arr` carries into the following runs. In `charge_vs_constant_force.py`, `t_arr` is rebuilt from the shorter `nt`, which changes the time step. Re-create `nt` and `t_arr` at the top of each loop iteration to keep the runs independent.
- **Mislabeled plot axis.** In `experiment.py` the plot's y-axis says "Exponent 1", but it shows `coe2_arr`, the post-kick coefficient.
- **Possible NaNs in `charge_vs_constant_force.py`.** The tail integral takes `np.sqrt` without clamping its argument to zero, unlike the other scripts.
- **Truncation typo in `n-particles_sim.py`.** The early-stop branch assigns `z_darr` instead of `zd_arr`, so the velocity array isn't truncated.
- **Last dynamic-mass sample in `waveWithKick.py`.** `dynamic_mass[-1]` is never set, so the mass plot drops to 0 at the final time.
- **Smeared source.** Gradients at the particle depend on `sigma_src` and `dx`. Check that results converge as you refine both.
