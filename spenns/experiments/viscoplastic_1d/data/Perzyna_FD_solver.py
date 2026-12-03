import numpy as np

def perzyna_FD(model_params, domain, FD_params, u_right_bc):
    '''
    Input:
    - mat_params: a dict containing E, rho, sigY, eta, nexp, c
    - domain: a dict containing L, T
    - FD_params: a dict containing Nx, CFL (only uniform grid supported)
    - u_right_bc: a function that takes a float as input and returns a float

    Every integration step is stored. Uniform steps below the CFL limit include
    both the initial state and the exact final time.

    Returns:
    - avg_stress_hist: shape (Nt,)
    - avg_strain_hist: shape (Nt,)
    - disp_hist: shape (Nt, Nx+1)
    - momentum_hist: shape (Nt, Nx+1)
    - accel_hist: shape (Nt, Nx+1)
    - strain_hist: shape (Nt, Nx)
    - strain_p_hist: shape (Nt, Nx) 
    - temp_hist: shape (Nt, Nx)
    - rho: scalar (constant density)
    - time_hist: shape (Nt,)
    '''

    # read material parameters
    E    = model_params['E']    # Young's modulus [Pa]
    rho  = model_params['rho']  # density [kg/m^3]
    sigY = model_params['sigY'] # yield stress [Pa]
    eta  = model_params['eta']  # viscosity parameter [Pa*s]
    nexp = model_params['nexp'] # Perzyna exponent n
    c    = model_params['c']    # volumetric heat capacity [J/(m^3*K)]

    # read domain
    L = domain['L'] # bar length [m]
    T = domain['T'] # simulation time [s]

    # read FD parameters
    Nx  = FD_params['Nx']  # number of cells (strain/stress points); nodes = Nx+1
    CFL = FD_params['CFL'] # CFL number (<=1)

    # mesh
    dx = L / Nx
    ce = np.sqrt(E / rho) # speed of elastic wave
    dt = CFL * dx / ce
    Nt = int(np.ceil(T / dt))
    dt = T / Nt

    # Helper: Macaulay bracket and sign-safe
    def macaulay(x):
        return np.maximum(x, 0.0)

    # -----------------------------
    # Grid (staggered)
    # -----------------------------
    u = np.zeros(Nx + 1)
    v = np.zeros_like(u)
    a = np.zeros_like(u)

    # Cells (centered between nodes)
    ep  = np.zeros(Nx)        # plastic strain
    eps = np.zeros(Nx)        # total strain
    sig = np.zeros(Nx)        # Cauchy stress
    th  = 298.0 * np.ones(Nx) # temperature

    # Storage for macroscopic response (averages and fields)
    avg_stress_hist = []
    avg_strain_hist = []
    disp_hist = []
    momentum_hist = []
    accel_hist = []
    strain_hist = []
    strain_p_hist = []
    temp_hist = []
    time_hist   = []

    # -----------------------------
    # Intial condition
    # -----------------------------
    # zero displacement, zero velocity, zero plastic strain

    # BC
    u[0]  = 0.0
    u[-1] = u_right_bc(0.0)

    # intial acceleration
    # Compute cell strains (centered difference)
    eps[:] = (u[1:] - u[:-1]) / dx

    # Elastic stress 
    sig[:] = E * (eps - ep)

    # Compute divergence of stress to get acceleration
    divsig = np.zeros_like(u)
    divsig[1:-1] = (sig[1:] - sig[:-1]) / dx
    a[1:-1] = divsig[1:-1] / rho

    # log intial state
    eps_bar = np.mean(eps)                   # average strain
    sig_bar = np.mean(sig)                   # average stress
    avg_strain_hist.append(eps_bar)
    avg_stress_hist.append(sig_bar)
    disp_hist.append(u.copy())
    momentum_hist.append(rho * v.copy())
    accel_hist.append(a.copy())
    strain_hist.append(eps.copy())
    strain_p_hist.append(ep.copy())
    temp_hist.append(th.copy())
    time_hist.append(0.0)

    # -----------------------------
    # Time stepping
    # -----------------------------
    for k in range(1, Nt + 1):
        t = T if k == Nt else k * dt

        # Update displacement (velocity Verlet)
        v[1:-1] += 0.5 * dt * a[1:-1] # half step velocity
        u[1:-1] += dt * v[1:-1]
        
        # Boundary conditions (Dirichlet)
        u[0]  = 0.0
        u[-1] = u_right_bc(t)
        
        # Update plastic strain
        #    ep_t = <(|sig|-sigY)/eta>^n * sign(sig)
        overstress = np.abs(sig) - sigY
        flow_mag   = macaulay(overstress / eta) ** nexp
        ep_dot     = flow_mag * np.sign(sig)     # same sign as stress
        ep        += dt * ep_dot

        # update temperature
        th += dt * ep_dot * sig / c

        # Compute cell strains (centered difference)
        eps[:] = (u[1:] - u[:-1]) / dx

        # Elastic stress 
        sig[:] = E * (eps - ep)

        # Compute divergence of stress to get acceleration
        divsig = np.zeros_like(u)
        divsig[1:-1] = (sig[1:] - sig[:-1]) / dx
        a[1:-1] = divsig[1:-1] / rho
        
        # update velocity (velocity Verlet)
        v[1:-1] += 0.5 * dt * a[1:-1] # next step velocity
        v[-1] = (u_right_bc(t) - u_right_bc(t - dt)) / dt

        # Record every time step.
        eps_bar = np.mean(eps) # average strain
        sig_bar = np.mean(sig) # average stress
        avg_strain_hist.append(eps_bar)
        avg_stress_hist.append(sig_bar)
        disp_hist.append(u.copy())
        momentum_hist.append(rho * v.copy())
        accel_hist.append(a.copy())
        strain_hist.append(eps.copy())
        strain_p_hist.append(ep.copy())
        temp_hist.append(th.copy())
        time_hist.append(t)

    return np.array(avg_stress_hist), np.array(avg_strain_hist), np.array(disp_hist), np.array(momentum_hist), np.array(accel_hist), np.array(strain_hist), np.array(strain_p_hist), np.array(temp_hist), rho, np.array(time_hist)
