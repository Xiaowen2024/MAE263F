"""R4: paired open-loop planning benchmark, `python plan.py <cond> [planner ...]`.

Targets: the tracked interior nodes' paths produced by the reference under
motion programs that no model was trained on: the 4 held-out calibration
programs (tasks 6-9) and 8 more drawn with another seed (tasks 10-17). The
commands that produced them are withheld; the gripper rotation schedule is
prescribed and shared by every planner.

Planners (identical start, bounds, loss, optimizer and iteration budget):
  oracle    plans with the reference physics itself (best achievable)
  baseline  the calibrated quadratic DER (calibrate.py)
  hybrid    the calibrated DER + learned energy term (hybrid.py)
Each plan is replayed open-loop in the reference; we report each planner's
predicted tracking RMSE and the replayed RMSE. Output: results/bench_<cond>.json
(the midterm's 4-task, 2-planner run is kept in plan_mismatch.json).
"""

import json
import sys
import time

from common import *  # noqa: F401,F403
from common import RESULTS, TRACKED, np, jax, jnp, sc, random_programs

from scipy.optimize import minimize

from calibrate import (CONDITIONS, N_CTRL, N_TRAIN, N_TEST, T_PROG, programs, reference,
                       trajectories)
from cable_twin import sim

BOUND = 0.15      # m, limit on each translation control offset
W_SMOOTH = 1e-3   # weight on second differences of the control points
MAX_IT = 40
N_EXTRA, EXTRA_SEED = 8, 7
N_OOD, OOD_SEED, OOD_ROT = 6, 11, 0.8   # --ood: larger gripper rolls than any training program
TOL = 5e-3        # m, a task succeeds if the replayed RMSE is below this


def tasks(s_init, ood=False):
    """(id, P, Rv) of every target program: held-out ones first, then the extra ones.
    With ood, instead N_OOD programs whose rotations are twice as large as in training."""
    if ood:
        n = int(round(T_PROG / sc.CableConfig.dt))
        B = sc.bspline_basis(n, N_CTRL)
        trans, rot = random_programs(N_OOD, N_CTRL, seed=OOD_SEED, rot_std=OOD_ROT)
        ps = np.asarray(s_init.q[-3:])
        return [(100 + j, *(np.asarray(a) for a in sc.commands(ps, B, trans[j], rot[j])))
                for j in range(N_OOD)]
    progs = programs(s_init)
    out = [(i, *progs[i]) for i in range(N_TRAIN, N_TRAIN + N_TEST)]
    n = int(round(T_PROG / sc.CableConfig.dt))
    B = sc.bspline_basis(n, N_CTRL)
    trans, rot = random_programs(N_EXTRA, N_CTRL, seed=EXTRA_SEED)
    ps = np.asarray(s_init.q[-3:])
    for j in range(N_EXTRA):
        P, Rv = sc.commands(ps, B, trans[j], rot[j])
        out.append((N_TRAIN + N_TEST + j, np.asarray(P), np.asarray(Rv)))
    return out


def planner_models(cond, rod_ref):
    cal = json.load(open(RESULTS / f"calibrate_{cond}.json"))
    EI, GJ, c = cal["fitted"]
    models = dict(oracle=rod_ref, baseline=rod_ref._replace(EI_nl=0.0, EI=EI, GJ=GJ, damping=c))
    if (RESULTS / f"hybrid_{cond}.npz").exists():
        from hybrid import load_hybrid
        models["hybrid"] = load_hybrid(cond, rod_ref)
    return models


def main(cond, only=None, ood=False):
    cfg, rod_ref, s_init, setup = reference(cond)
    models = planner_models(cond, rod_ref)
    if only:
        models = {k: models[k] for k in only}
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
    own = CONDITIONS[cond][1] == "own"
    ref = (cfg, rod_ref, s_init, setup)

    def replay(ctrls, Rv):
        """Tracked-node paths when each plan is replayed open-loop in the reference."""
        if own:
            return [np.asarray(track_ref(jnp.asarray(c), Rv)) for c in ctrls]
        progs = [(ps + B @ np.concatenate([np.zeros((1, 3)), c], 0), np.asarray(Rv)) for c in ctrls]
        return [X[:, list(TRACKED)] for X in trajectories(cond, progs, ref=ref)]

    task_list = tasks(s_init, ood)
    targets = trajectories(cond, [(P, Rv) for _, P, Rv in task_list], ref=ref)

    out = []
    for (task, _, Rv), X_target in zip(task_list, targets):
        Y = jnp.asarray(X_target[:, list(TRACKED)])
        Rv = jnp.asarray(Rv)
        rows = []
        for name in models:
            hist = []

            def fun(x):
                (v, tr), g = vg[name](jnp.asarray(x), Rv, Y)
                if not np.isfinite(float(v)):    # failed Newton solve: reject the probe
                    return 1e3, np.zeros_like(x)
                hist.append(float(np.sqrt(tr)))
                return float(v), np.asarray(g)

            t0 = time.time()
            res = minimize(fun, np.zeros((N_CTRL - 1) * 3), jac=True, method="L-BFGS-B",
                           bounds=[(-BOUND, BOUND)] * ((N_CTRL - 1) * 3),
                           options=dict(maxiter=MAX_IT, maxfun=MAX_IT + 10))
            t_plan = time.time() - t0
            ctrl = res.x.reshape(-1, 3)
            Y_pred = tracked(models[name], jnp.asarray(ctrl), Rv)
            pred = float(np.sqrt(np.mean(np.sum((np.asarray(Y_pred) - np.asarray(Y)) ** 2, -1))))
            rows.append(dict(task=task, planner=name, predicted_rmse=pred, idle_rmse=hist[0],
                             n_eval=len(hist), time=t_plan, hist=hist, ctrl=ctrl.tolist()))
        for r, Y_rep in zip(rows, replay([np.array(r["ctrl"]) for r in rows], Rv)):
            rep = float(np.sqrt(np.mean(np.sum((Y_rep - np.asarray(Y)) ** 2, -1))))
            r.update(replayed_rmse=rep, success=rep < TOL, Y_rep=Y_rep.tolist())
            print(f"{cond} task {task} {r['planner']:8s}: idle {1e3*r['idle_rmse']:.2f} mm, "
                  f"predicted {1e3*r['predicted_rmse']:.2f} mm, replayed {1e3*rep:.2f} mm "
                  f"({r['n_eval']} evals, {r['time']:.0f} s)", flush=True)
        out += rows
        json.dump(out, open(RESULTS / f"bench_{cond}{'_ood' if ood else ''}"
                                  f"{'_' + '_'.join(only) if only else ''}.json", "w"))

    for name in models:
        rep = np.array([r["replayed_rmse"] for r in out if r["planner"] == name])
        print(f"{name:8s}: replayed mean {1e3*rep.mean():.2f} mm, success {np.mean(rep < TOL):.0%}")


if __name__ == "__main__":
    args = [a for a in sys.argv[2:] if a != "--ood"]
    main(sys.argv[1], args or None, ood="--ood" in sys.argv)
