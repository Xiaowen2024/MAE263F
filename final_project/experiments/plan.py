"""R2: first end-to-end planning test under model mismatch.

Targets: the tracked interior nodes' paths from held-out motion programs of the
mismatch reference (the commands that produced them are withheld; the gripper
rotation schedule is prescribed and shared by every planner).
Planners (identical start, bounds, loss, optimizer and iteration budget):
  oracle    plans with the reference physics itself (upper bound)
  baseline  plans with the calibrated quadratic DER (calibrate_mismatch.json)
Each plan is replayed open-loop in the reference; we report the planner's
predicted tracking RMSE and the replayed RMSE.
"""

import json
import time

from common import *  # noqa: F401,F403
from common import RESULTS, TRACKED, np, jax, jnp, sc

from scipy.optimize import minimize

from calibrate import N_CTRL, N_TRAIN, T_PROG, reference
from cable_twin import sim

TASKS = [N_TRAIN + i for i in range(4)]
BOUND = 0.15      # m, limit on each translation control offset
W_SMOOTH = 1e-3   # weight on second differences of the control points
MAX_IT = 40

cfg, rod_ref, s_init, setup = reference("mismatch")
cal = json.load(open(RESULTS / "calibrate_mismatch.json"))
EI, GJ, c = cal["fitted"]
rod_base = rod_ref._replace(EI_nl=0.0, EI=EI, GJ=GJ, damping=c)
models = dict(oracle=rod_ref, baseline=rod_base)

ref = np.load(RESULTS / "reference_mismatch.npz")
opt = sc.options(cfg)
n = int(round(T_PROG / cfg.dt))
B = sc.bspline_basis(n, N_CTRL)
ps = np.asarray(s_init.q[-3:])
nodes = jnp.array(TRACKED)


def tracked(rod, ctrl, Rv):
    P = ps + B @ jnp.concatenate([jnp.zeros((1, 3)), ctrl], 0)
    _, qs = sim.rollout(s_init, rod, P, Rv, setup, opt)
    return sim.node_positions(qs, nodes)


def objective(rod, ctrl, Rv, Y):
    track = jnp.mean(jnp.sum((tracked(rod, ctrl, Rv) - Y) ** 2, -1))
    full = jnp.concatenate([jnp.zeros((1, 3)), ctrl], 0)
    smooth = jnp.mean(jnp.sum(jnp.diff(full, 2, axis=0) ** 2, -1))
    return track + W_SMOOTH * smooth, track


vg = {k: jax.jit(jax.value_and_grad(lambda x, Rv, Y, r=r: objective(r, x.reshape(-1, 3), Rv, Y),
                                    has_aux=True)) for k, r in models.items()}
track_ref = jax.jit(lambda ctrl, Rv: tracked(rod_ref, ctrl, Rv))

out = []
for task in TASKS:
    Rv = jnp.asarray(ref["Rv"][task])
    Y = jnp.asarray(ref["X_test"][task - N_TRAIN][:, list(TRACKED)])
    for name in models:
        hist = []

        def fun(x):
            (v, tr), g = vg[name](jnp.asarray(x), Rv, Y)
            hist.append(float(np.sqrt(tr)))
            return float(v), np.asarray(g)

        t0 = time.time()
        res = minimize(fun, np.zeros((N_CTRL - 1) * 3), jac=True, method="L-BFGS-B",
                       bounds=[(-BOUND, BOUND)] * ((N_CTRL - 1) * 3),
                       options=dict(maxiter=MAX_IT, maxfun=MAX_IT + 10))
        ctrl = res.x.reshape(-1, 3)
        Y_pred = tracked(models[name], jnp.asarray(ctrl), Rv)
        Y_rep = track_ref(jnp.asarray(ctrl), Rv)
        pred = float(np.sqrt(np.mean(np.sum((np.asarray(Y_pred) - np.asarray(Y)) ** 2, -1))))
        rep = float(np.sqrt(np.mean(np.sum((np.asarray(Y_rep) - np.asarray(Y)) ** 2, -1))))
        idle = hist[0]
        out.append(dict(task=task, planner=name, predicted_rmse=pred, replayed_rmse=rep,
                        idle_rmse=idle, n_eval=len(hist), time=time.time() - t0, hist=hist,
                        ctrl=ctrl.tolist(), Y_rep=np.asarray(Y_rep).tolist()))
        print(f"task {task} {name:8s}: idle {1e3*idle:.2f} mm, predicted {1e3*pred:.2f} mm, "
              f"replayed {1e3*rep:.2f} mm ({len(hist)} evals, {time.time()-t0:.0f} s)", flush=True)

json.dump(out, open(RESULTS / "plan_mismatch.json", "w"))
