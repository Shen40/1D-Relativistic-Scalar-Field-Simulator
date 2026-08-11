# Joint Evolution of a Massive Scalar Field and its N-singularities
## These simulations follow the Finite Difference Method to numerically approximate the evolution of the scalar field and its singularities. 

Using the general formula:

$u_i^{n+1} = 2u_i^n-u_i^{n-1}+C^2(u_{i+1}^n-2u_i^n+u_{i+1}^n)$

    
### In the repository, there are 4 simulation instances:


wave_with_kick.py - Single particle case and incoming radiation


2Charge_noRad.py - Two-particle case with no incoming radiation


n-particle_sim.py - Customizable N-particle simulation 


waveSim_time_bar.py - Single particle case and incoming radiation. It has an interactive time bar that better visualizes the field at each time step. 
