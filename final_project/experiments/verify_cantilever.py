"""V2: static cantilever under self-weight.

References:
  Euler-Bernoulli (small deflection):  delta / L = Lambda / 8,  Lambda = w L^3 / EI
  Inextensible elastica (any deflection), solved with scipy.solve_bvp:
      theta'' = -Lambda (1 - s) cos(theta),  theta(0) = 0, theta'(1) = 0,  z' = sin(theta)
  (s = arc length / L, theta = slope angle below horizontal.)

The DER static state is reached with implicit Euler at a very large time step
while gravity is ramped from 0 to its full value (load continuation).
"""

from common import *  # noqa: F401,F403
from common import BLUE, ORANGE, GRAY, COL_W, RESULTS, save, plt, np, jax, jnp

from scipy.integrate import solve_bvp

from cable_twin import geometry as geo, rod as rodm, stepper as st

L, r0, rho, g = 0.2, 1e-3, 1000.0, 9.81
w = rho * np.pi * r0**2 * g


def elastica_tip(Lam):
    s = np.linspace(0, 1, 201)

    def ode(s, y):
        return np.vstack([y[1], -Lam * (1 - s) * np.cos(y[0]), np.sin(y[0])])

    def bc(ya, yb):
        return np.array([ya[0], yb[1], ya[2]])

    y0 = np.zeros((3, s.size))
    sol = None
    for lam in np.linspace(min(Lam, 1.0), Lam, 8):   # continuation in the load
        def ode_l(s, y, lam=lam):
            return np.vstack([y[1], -lam * (1 - s) * np.cos(y[0]), np.sin(y[0])])
        sol = solve_bvp(ode_l, bc, s, y0 if sol is None else sol.sol(s), tol=1e-10, max_nodes=100000)
        assert sol.success
    return sol.sol(1.0)[2]


def der_tip(Lam, nv, n_load=20):
    EI = w * L**3 / Lam
    E = 4 * EI / (np.pi * r0**4)
    nodes = geo.hw3_clamped_straight_nodes(nv, L)
    rod, s = rodm.make_rod(nodes, E, 0.5, rho, r0)
    Fg = rod.Fg
    bc = st.Constraints.from_fixed(np.arange(7), geo.n_dof(nv))
    opt = st.SolverOptions(dt=1e3, tol=1e-11 * EI / L**2 * 1e3, max_iter=60)

    @jax.jit
    def stepj(s, a):
        s, info = st.step_with_info(s, rod._replace(Fg=a * Fg), s.q[:7], bc, opt)
        return s._replace(u=jnp.zeros_like(s.u)), info

    for a in list(np.linspace(0, 1, n_load + 1)[1:]) + [1.0] * 5:
        s, info = stepj(s, a)
        assert bool(info[0]), (Lam, nv, a, info)
    return -float(s.q[-1]) / L     # tip z (last DOF) below the clamp, / L


if __name__ == "__main__":
    lams = np.array([0.1, 0.3, 1, 2, 4, 7, 10, 15, 20, 30])
    el = np.array([elastica_tip(l) for l in lams])
    der = np.array([der_tip(l, 41) for l in lams])
    for l, a, b in zip(lams, el, der):
        print(f"Lambda {l:5.1f}: elastica {a:.5f}  DER {b:.5f}  EB {l/8:.5f}  rel.err {abs(b-a)/a:.2e}")

    nvs = np.array([6, 11, 21, 41, 81, 161])
    lam_c = 5.0
    ref = elastica_tip(lam_c)
    conv = np.array([der_tip(lam_c, n) for n in nvs])
    errs = np.abs(conv - ref) / ref
    rates = np.log(errs[:-1] / errs[1:]) / np.log((nvs[1:] - 2) / (nvs[:-1] - 2))
    print("convergence (Lambda=5):", list(zip(nvs, conv, errs)), "observed order", rates)
    np.savez(RESULTS / "verify_cantilever.npz", lams=lams, el=el, der=der, nvs=nvs, conv=conv,
             errs=errs, ref=ref)

    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.75), gridspec_kw=dict(wspace=0.45))
    lf = np.linspace(0, lams.max(), 200)
    a.plot(lf, lf / 8, color=GRAY, ls=":", lw=1.2, label="Euler-Bernoulli")
    ld = np.linspace(0.05, lams.max(), 60)
    a.plot(ld, [elastica_tip(l) for l in ld], color=GRAY, lw=2.5, alpha=0.6, label="Elastica")
    a.plot(lams, der, "o", color=BLUE, ms=3.5, label="DER ($N$=41)")
    a.set_ylim(0, 1.0)
    a.set_xlabel(r"Load $\Lambda = wL^3/EI$ [-]")
    a.set_ylabel(r"Tip deflection $\delta/L$ [-]")
    a.legend(loc="lower right", handlelength=1.5)
    b.loglog(nvs - 2, errs, "o-", color=BLUE, ms=3.5, label="DER")
    xs = np.array([4, 159])
    b.loglog(xs, errs[0] * (xs[0] / xs) ** 1, color=GRAY, ls=":", lw=1.0, label="slope $-1$")
    b.set_xlabel("Free edges $N-2$ [-]")
    b.set_ylabel(r"Rel. error vs elastica [-]")
    b.legend(loc="lower left", handlelength=1.5)
    save(fig, "verify_cantilever")
