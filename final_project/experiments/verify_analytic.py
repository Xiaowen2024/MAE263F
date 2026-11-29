"""V3: closed-form checks through the clamp + gripper boundary conditions, and
V4: adjoint gradients of a full 3D rollout against central finite differences.

Axial: gravity off, gripper pulls the end by delta. The clamp holds the first
  edge and the gripper the last edge rigidly, so the stretch acts over the N-3
  middle edges, length L - 2 l:  T = EA delta / (L - 2 l).
Twist: gravity off, gripper rolls by phi about the rod axis. Twist is resisted at
  the N-2 interior nodes, each with Voronoi length l:  M = GJ phi / ((N-2) l).
  phi is ramped past 2 pi to exercise the reference-twist / angle unwrapping.
The reaction (force / moment the gripper applies) is the residual on its DOFs.
"""

import json

from common import *  # noqa: F401,F403
from common import RESULTS, np, jax, jnp, sc, random_programs, p_start, TRACKED

from cable_twin import boundary as bd, sim, stepper as st
from cable_twin.geometry import theta_dof

cfg = sc.CableConfig()
out = {}

# ---------------- V3: axial and twist ----------------
rod, s0 = sc.make(cfg, Fg=None)
rod = rod._replace(Fg=jnp.zeros_like(s0.q), damping=0.0)
setup = bd.make_setup(s0)
nv, l = cfg.nv, float(rod.ref_len[-1])
opt = st.SolverOptions(dt=1e3, tol=1e-12, max_iter=50)


@jax.jit
def static_step(s, p, rv):
    vals = bd.bc_values(setup, s, p, bd.rotvec_to_matrix(rv))
    s, info = st.step_with_info(s, rod, vals, setup.bc, opt)
    s = s._replace(u=jnp.zeros_like(s.u))
    f = st.residual(s.q, s, rod, opt.dt)   # u = 0, q = q_n: pure (negative) internal force
    return s, f, info


p0 = np.asarray(setup.ref.p0)
delta = 1e-3 * cfg.length
s = s0
for a in np.linspace(0, 1, 6)[1:]:
    s, f, info = static_step(s, p0 + np.array([a * delta, 0, 0]), np.zeros(3))
T_sim = float(f[4 * (nv - 2)] + f[4 * (nv - 1)])
T_th = float(rod.EA) * delta / (cfg.length - 2 * l)
out["axial"] = dict(sim=T_sim, theory=T_th, rel_err=abs(T_sim - T_th) / T_th)

twist = []
s = s0
phis = np.linspace(0, 3 * np.pi, 61)[1:]
for phi in phis:
    s, f, info = static_step(s, p0, np.array([phi, 0, 0]))
    assert bool(info[0])
    M_sim = float(f[theta_dof(nv - 2)])
    M_th = float(rod.GJ) * phi / ((nv - 2) * l)
    th = np.asarray(s.q[3::4])
    lin = phi * np.arange(nv - 1) / (nv - 2)
    twist.append(dict(phi=float(phi), M_sim=M_sim, M_th=M_th, rel_err=abs(M_sim - M_th) / M_th,
                      theta_dev=float(np.abs(th - lin).max())))
out["twist_max_rel_err"] = max(t["rel_err"] for t in twist)
out["twist_max_theta_dev"] = max(t["theta_dev"] for t in twist)
out["twist_final_phi"] = float(phis[-1])
print(json.dumps({k: v for k, v in out.items()}, indent=1))

# ---------------- V4: gradient check ----------------
rod, s0 = sc.make(cfg)
s_init, setup = sc.settle(cfg, rod, s0)
opt = sc.options(cfg, tol=1e-12)
T = 100
B = sc.bspline_basis(T, 6)
trans, rot = random_programs(1, 6, seed=7)
trans, rot = trans[0], rot[0]
ps = p_start(s_init)
nodes = jnp.array(TRACKED)


def loss(EI, GJ, c, ctrl, rctrl):
    r = rod._replace(EI=EI, GJ=GJ, damping=c)
    P, Rv = sc.commands(ps, B, ctrl, rctrl)
    _, qs = sim.rollout(s_init, r, P, Rv, setup, opt)
    y = sim.node_positions(qs, nodes)
    return jnp.mean(jnp.sum((y - 0.01) ** 2, -1))


args = [rod.EI, rod.GJ, rod.damping, trans, rot]
g = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3, 4)))(*args)
lj = jax.jit(loss)
rows = []
for name, i, idx in [("EI", 0, None), ("GJ", 1, None), ("damping c", 2, None),
                     ("trans. ctrl (2,y)", 3, (2, 1)), ("trans. ctrl (4,z)", 3, (4, 2)),
                     ("rot. ctrl (3,x)", 4, (3, 0))]:
    for h_rel in (1e-3, 1e-5):
        a, b = list(args), list(args)
        if idx is None:
            h = h_rel * float(args[i])
            a[i], b[i] = args[i] + h, args[i] - h
            ad = float(g[i])
        else:
            h = h_rel
            d = np.zeros_like(args[i]); d[idx] = h
            a[i], b[i] = args[i] + d, args[i] - d
            ad = float(g[i][idx])
        fd = float((lj(*a) - lj(*b)) / (2 * h))
        rows.append(dict(param=name, h_rel=h_rel, adjoint=ad, fd=fd, rel_err=abs(ad - fd) / abs(fd)))
        print(rows[-1])
out["gradcheck"] = rows
json.dump(dict(out, twist=twist), open(RESULTS / "verify_analytic.json", "w"), indent=1)
