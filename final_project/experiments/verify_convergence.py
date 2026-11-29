"""V5: convergence on the benchmark scene (clamp + gripper, gravity, damping).

(a) time step: one fixed 3D motion program (1 s) at dt = 40 ... 2.5 ms, compared
    with dt = 0.625 ms. Implicit Euler is first order, so error ~ dt.
(b) number of nodes: the cable's mid-length point, at rest after settling and
    at the end of the same motion, for N = 11 ... 81, compared with N = 161.
"""

from common import *  # noqa: F401,F403
from common import BLUE, ORANGE, GRAY, COL_W, RESULTS, save, plt, np, jax, jnp, sc, random_programs

from dataclasses import replace

from cable_twin import sim
from cable_twin.geometry import positions

T_MOVE = 1.0
trans, rot = random_programs(1, 6, seed=11)
trans, rot = trans[0], rot[0]


def run(cfg, s_init, setup, rod, dt):
    n = int(round(T_MOVE / dt))
    B = sc.bspline_basis(n, 6)
    P, Rv = sc.commands(np.asarray(s_init.q[-3:]), B, trans, rot)
    opt = sc.options(cfg)._replace(dt=dt)
    fin, qs, info = jax.jit(lambda s: sim.rollout_with_info(s, rod, P, Rv, setup, opt))(s_init)
    assert bool(info[0].all()), dt
    return np.asarray(fin.q), np.asarray(qs), int(info[1].max())


def midpoint(q):
    x = positions(q)
    nv = x.shape[0]
    return x[(nv - 1) // 2]


# ---- (a) time step ----
cfg = sc.CableConfig()
rod, s0 = sc.make(cfg)
s_init, setup = sc.settle(cfg, rod, s0)
dts = np.array([0.04, 0.02, 0.01, 0.005, 0.0025])
q_ref, _, _ = run(cfg, s_init, setup, rod, 0.000625)
x_ref = positions(q_ref)
err_dt = []
for dt in dts:
    q, _, it = run(cfg, s_init, setup, rod, dt)
    err_dt.append(np.abs(positions(q) - x_ref).max())
    print(f"dt {dt}: max node error at t=1s {err_dt[-1]:.3e} m, max Newton iters {it}")
err_dt = np.array(err_dt)
print("observed order (dt):", np.log(err_dt[:-1] / err_dt[1:]) / np.log(2))

# ---- (b) number of nodes ----
nvs = np.array([11, 21, 41, 81, 161])
mid_rest, mid_move = [], []
for nv in nvs:
    c = replace(cfg, nv=int(nv))
    r, s0n = sc.make(c)
    si, su = sc.settle(c, r, s0n)
    q, _, _ = run(c, si, su, r, 0.01)
    mid_rest.append(midpoint(np.asarray(si.q)))
    mid_move.append(midpoint(q))
    print(f"N {nv}: rest mid {mid_rest[-1]}, moved mid {mid_move[-1]}")
mid_rest, mid_move = np.array(mid_rest), np.array(mid_move)
e_rest = np.linalg.norm(mid_rest[:-1] - mid_rest[-1], axis=1)
e_move = np.linalg.norm(mid_move[:-1] - mid_move[-1], axis=1)
print("observed order (N, rest):", np.log(e_rest[:-1] / e_rest[1:]) / np.log(2))
print("observed order (N, moved):", np.log(e_move[:-1] / e_move[1:]) / np.log(2))
np.savez(RESULTS / "verify_convergence.npz", dts=dts, err_dt=err_dt, nvs=nvs, mid_rest=mid_rest,
         mid_move=mid_move, e_rest=e_rest, e_move=e_move)

from make_figures import fig_convergence  # noqa: E402
fig_convergence()
