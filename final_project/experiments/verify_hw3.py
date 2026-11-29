"""V1: the JAX stepper against the homework 3 solver (independent NumPy code with
hand-derived gradients), on homework 3's naturally curved clamped rod under gravity."""

import time

from common import *  # noqa: F401,F403
from common import GRAY, BLUE, ORANGE, COL_W, PROJECT, RESULTS, save, plt, np, jax

sys.path.insert(0, str(PROJECT.parent / "homework_3"))
import custom_der  # noqa: E402

from cable_twin import geometry as geo, rod as rodm, stepper as st  # noqa: E402

nv, L, E, natR, dt, T = 20, 0.2, 1e7, 0.02, 0.01, 2.0
n = int(round(T / dt))

nodes = geo.arc_nodes(nv, L, natR)
rod, s = rodm.make_rod(nodes, E, 0.5, 1000.0, 1e-3, mass_lengths=np.full(nv - 1, L / (nv - 1)))
bc = st.Constraints.from_fixed(np.arange(7), geo.n_dof(nv))
opt = st.SolverOptions(dt=dt, tol=1e-12)
stepj = jax.jit(lambda s: st.step_with_info(s, rod, s.q[:7], bc, opt))
ours, iters = [], []
t0 = time.time()
for k in range(n):
    s, info = stepj(s)
    ours.append(np.asarray(s.q[-3:]))
    iters.append(int(info[1]))
t_ours = time.time() - t0

p = custom_der.set_up(nv, L, E, [0, 0, -9.81], natR)
p["tol"] = 1e-10   # tighter than homework 3's default, so the comparison sees the model, not the tolerance
ref = []
t0 = time.time()
for k in range(n):
    p = custom_der.step(p, dt)
    ref.append(p["q0"][-3:].copy())
t_ref = time.time() - t0

ours, ref = np.array(ours), np.array(ref)
t = dt * np.arange(1, n + 1)
err = np.linalg.norm(ours - ref, axis=1)
print(f"max tip difference {err.max():.3e} m, tip excursion {np.ptp(ref[:, 2]):.3e} m")
print(f"time: ours {t_ours:.1f} s (incl. compile), hw3 {t_ref:.1f} s; Newton iters/step {np.mean(iters):.2f}")
np.savez(RESULTS / "verify_hw3.npz", t=t, ours=ours, ref=ref, err=err, t_ours=t_ours, t_ref=t_ref, iters=np.array(iters))


from make_figures import fig_hw3  # noqa: E402
fig_hw3()
