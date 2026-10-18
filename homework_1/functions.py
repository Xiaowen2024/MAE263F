import numpy as np


# Gradient of the spring energy
def gradEs(xa, xb, k):
    return k * (xb - xa) * np.array([-1, 1])
    
# Hessian of the spring energy  
def hessEs(k):
    return k * np.array([[1, -1], [-1, 1]])

# Damper force vector
def dampingForce(xa_new, xb_new, xa_old, xb_old, b, dt):
    return b * ( (xb_new - xb_old) / dt - (xa_new - xa_old) / dt) * np.array([-1, 1])

def dampingForceExplicit(ua, ub, b):
    return b * ( ub -  ua) * np.array([-1, 1])

# Derivative of dampingForce
def dampingJacobian(b, dt):
    return b / dt * np.array([[1, -1], [-1, 1]])

# Full residual f and jacobian 
# Residual: N + 1 by 1 
# Jacobian: N + 1 by N + 1
def getFJ(x_new, x_old, u_old, params):
    N = x_new.size - 1
    m = np.asarray(params.m).reshape(-1)  # shape: (N + 1,)
    inertia = m * ((x_new - x_old) / params.dt - u_old) / params.dt
    
    gravity_force = m * params.g
    
    f = np.zeros(N + 1)
    J = np.zeros((N + 1, N + 1))
    
    for i in range(1, N + 1):
        idx = [i - 1, i]
        # spring f and J
        f[idx] += gradEs(x_new[i-1], x_new[i], params.k[i])
        J[np.ix_(idx, idx)] += hessEs(params.k[i])
        
        # damper f and J
        f[idx] += dampingForce(x_new[i-1], x_new[i], x_old[i-1], x_old[i], params.b[i], params.dt)
        J[np.ix_(idx, idx)] += dampingJacobian(params.b[i], params.dt)
       
    f += inertia - gravity_force
    J += np.diag(m / params.dt ** 2)
    return f, J
   
    
def implicitEulerStep(x_old, u_old, params):
    N = x_old.size - 1
    free_idx = np.arange(1, N + 1)
    x_new = x_old.copy()
    f, J = getFJ(x_new, x_old, u_old, params)
    err = np.linalg.norm(f[free_idx], ord=np.inf)
    # this is one step for x_new, just repeating many times until we find an accurate enough answer
    max_iterations = 50
    iterations = 0
    while err > params.eps:
        x_new[free_idx] -= np.linalg.solve(J[np.ix_(free_idx, free_idx)], f[free_idx])
        f, J = getFJ(x_new, x_old, u_old, params)
        err = np.linalg.norm(f[free_idx], ord=np.inf)
        iterations += 1
        if iterations >= max_iterations:
            raise RuntimeError(
                f"Newton iteration did not converge: residual = {err:.3e}"
            )
    u_new = (x_new - x_old) / params.dt
    return x_new, u_new

def explicitEulerStep(x_old, u_old, params):
    N = x_old.size - 1
    free_idx = np.arange(1, N + 1)
    f = np.zeros(N + 1)
    
    for i in range(1, N + 1):
        idx = [i - 1, i]
        # spring f
        f[idx] += gradEs(x_old[i-1], x_old[i], params.k[i])
       
        # damper f
        f[idx] += dampingForceExplicit(u_old[i-1], u_old[i], params.b[i])
    
    a = np.zeros(N + 1)
    a[free_idx] = (
        params.g
        - f[free_idx] / params.m[free_idx]
    )
    u_new = u_old + a * params.dt
    x_new = x_old + u_old * params.dt
    x_new[0] = x_old[0]
    u_new[0] = 0.0
    return x_new, u_new
    
def simulate(params, T, eps, x_init, u_init, implicit):
    x_old = np.asarray(x_init, dtype=float).copy()
    u_old = np.asarray(u_init, dtype=float).copy()
    num_steps = int(np.round(T / params.dt))

    params.eps = eps
    step = implicitEulerStep if implicit else explicitEulerStep

    times = np.arange(num_steps + 1, dtype=float) * params.dt
    x_history = np.zeros((num_steps + 1, x_old.size))
    u_history = np.zeros((num_steps + 1, u_old.size))
    x_history[0] = x_old
    u_history[0] = u_old

    for step_idx in range(1, num_steps + 1):
        x_new, u_new = step(x_old, u_old, params)
        x_history[step_idx] = x_new
        u_history[step_idx] = u_new
        x_old, u_old = x_new, u_new

    return times, x_history, u_history
