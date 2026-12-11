"""R1: calibrate the physics-only baseline (EI, GJ, c) from multi-step trajectories.

Reference conditions (proposal Sec. IV-A), see CONDITIONS:
  matched   reference = the same quadratic DER model (true parameters known)
  mismatch  reference has an extra quartic bending term, EI_nl = EI / kappa_c^2,
            kappa_c = 15 1/m (the bending moment doubles at |kappa| = 15 1/m)
  dm_*      the same physics simulated by DisMech (dismech_ref.py) instead of
            cable_twin; *_fine runs DisMech at dt / 4 (a time-converged reference)

Data: random motion programs (gripper translation + rotation splines, 1.5 s each),
split by whole program: 6 for training, 4 held out. Every rollout starts from
the reference's own rest state (the "observed" initial state).
Fit: L-BFGS on log-parameters, loss = mean squared centerline error over all
nodes and steps, gradients from the adjoint.
"""

import json
import sys
import time
from dataclasses import replace

from common import *  # noqa: F401,F403
from common import RESULTS, np, jax, jnp, sc, random_programs

from scipy.optimize import minimize

from cable_twin import sim
from cable_twin.boundary import make_setup
from cable_twin.geometry import positions

KAPPA_C = 15.0
T_PROG, N_CTRL = 1.5, 6
N_TRAIN, N_TEST = 6, 4
INIT_SCALE = dict(EI=0.5, GJ=2.0, damping=0.3)   # initial guess = true value x scale


# name: (quartic bending in the reference, reference simulator, DisMech substeps per step)
CONDITIONS = {
    "matched": (False, "own", 1),
    "mismatch": (True, "own", 1),
    "dm_matched": (False, "dismech", 1),
    "dm_mismatch": (True, "dismech", 1),
    "dm_matched_fine": (False, "dismech", 4),      # time-converged reference (dt / 4)
    "dm_mismatch_fine": (True, "dismech", 4),
}


def reference(cond):
    """Scene config, true-physics RodParams (in cable_twin), the reference's rest
    state (the observed initial state of every rollout) and the boundary set-up."""
    quartic, src, substeps = CONDITIONS[cond]
    cfg = sc.CableConfig()
    if quartic:
        rod, _ = sc.make(cfg)
        cfg = replace(cfg, EI_nl=float(rod.EI) / KAPPA_C**2)
    rod, s0 = sc.make(cfg)
    if src == "own":
        s_init, setup = sc.settle(cfg, rod, s0)
    else:
        import dismech_bridge
        out = dismech_bridge.simulate(cfg, np.zeros((0, 1, 3)), np.zeros((0, 1, 3)), substeps)
        s_init = s0._replace(q=jnp.asarray(out["q_rest"]), u=jnp.zeros_like(s0.u),
                             a1=jnp.asarray(out["a1_rest"]),
                             ref_twist=jnp.asarray(out["ref_twist_rest"]), t=jnp.asarray(0.0))
        setup = make_setup(s0)
    return cfg, rod, s_init, setup


def trajectories(cond, progs, ref=None, strains=False):
    """Reference node trajectories (T, nv, 3) for a list of (P, Rv) programs.
    With strains, also |khat| and tauhat per step and interior node (DisMech only)."""
    quartic, src, substeps = CONDITIONS[cond]
    cfg, rod, s_init, setup = ref or reference(cond)
    if src == "own":
        assert not strains
        opt = sc.options(cfg)
        roll = jax.jit(lambda P, Rv: sim.rollout_with_info(s_init, rod, P, Rv, setup, opt))
        X = []
        for P, Rv in progs:
            _, qs, (ok, _, _) = roll(P, Rv)
            assert bool(np.all(ok)), "Newton did not converge in a reference rollout"
            X.append(np.asarray(node_traj(qs)))
        return X
    import dismech_bridge
    out = dismech_bridge.simulate(cfg, np.stack([np.asarray(p[0]) for p in progs]),
                                  np.stack([np.asarray(p[1]) for p in progs]), substeps)
    assert bool(np.all(out["ok"])), "DisMech did not converge in a reference rollout"
    X = list(out["X"])
    if not strains:
        return X
    vor = np.asarray(rod.voronoi_len)
    k = np.linalg.norm(out["kappa"] - np.asarray(rod.kappa_bar), axis=-1) / vor
    return X, k, (out["tau"] - np.asarray(rod.twist_bar)) / vor


def programs(s_init):
    n = int(round(T_PROG / sc.CableConfig.dt))
    B = sc.bspline_basis(n, N_CTRL)
    trans, rot = random_programs(N_TRAIN + N_TEST, N_CTRL, seed=2026)
    ps = np.asarray(s_init.q[-3:])
    return [tuple(np.asarray(a) for a in sc.commands(ps, B, trans[i], rot[i]))
            for i in range(N_TRAIN + N_TEST)]


def node_traj(qs):
    return jax.vmap(positions)(qs)          # (T, nv, 3)


def main(cond):
    cfg, rod_ref, s_init, setup = reference(cond)
    opt = sc.options(cfg)
    progs = programs(s_init)
    roll = jax.jit(lambda rod, P, Rv: sim.rollout(s_init, rod, P, Rv, setup, opt)[1])
    roll_info = jax.jit(lambda rod, P, Rv: sim.rollout_with_info(s_init, rod, P, Rv, setup, opt))

    def checked(rod, P, Rv):
        _, qs, (ok, _, _) = roll_info(rod, P, Rv)
        assert bool(np.all(ok)), "Newton did not converge in a rollout"
        return np.asarray(node_traj(qs))

    X_ref = trajectories(cond, progs, ref=(cfg, rod_ref, s_init, setup))

    # the baseline: quadratic model, same solver, unknown (EI, GJ, c)
    rod_base = rod_ref._replace(EI_nl=0.0)
    names = ("EI", "GJ", "damping")
    true = np.array([float(getattr(rod_ref, k)) for k in names])
    x0 = np.log(true * np.array([INIT_SCALE[k] for k in names]))

    def model(logp):
        p = jnp.exp(logp)
        return rod_base._replace(EI=p[0], GJ=p[1], damping=p[2])

    def loss_one(logp, P, Rv, X):
        X_m = node_traj(sim.rollout(s_init, model(logp), P, Rv, setup, opt)[1])
        return jnp.mean(jnp.sum((X_m - X) ** 2, -1))

    vg = jax.jit(jax.value_and_grad(loss_one))
    train = list(zip(progs[:N_TRAIN], X_ref[:N_TRAIN]))
    hist = []

    # A rollout whose Newton solve fails returns a meaningless (huge) loss; L-BFGS-B
    # then rejects that probe. Reported numbers are re-evaluated with `checked`.
    def fun(logp):
        v, g = 0.0, np.zeros(3)
        for (P, Rv), X in train:
            vi, gi = vg(jnp.asarray(logp), P, Rv, X)
            v += float(vi) / N_TRAIN
            g += np.asarray(gi) / N_TRAIN
        hist.append(dict(loss=v, params=np.exp(logp).tolist(), t=time.time() - t0))
        print(cond, len(hist), f"rmse {1e3*np.sqrt(v):.3f} mm", np.exp(logp) / true, flush=True)
        return v, g

    t0 = time.time()
    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=60, ftol=1e-14, gtol=1e-12))
    fitted = np.exp(res.x)

    def rmse_t(rod, idx):
        """Centerline RMSE vs time for each program in idx: (len(idx), T)."""
        out = []
        for i in idx:
            X_m = checked(rod, *progs[i])
            out.append(np.sqrt(np.mean(np.sum((X_m - X_ref[i]) ** 2, -1), axis=1)))
        return np.array(out)

    test = range(N_TRAIN, N_TRAIN + N_TEST)
    init_rod, fit_rod = model(x0), model(res.x)
    r = dict(
        cond=cond, names=names, true=true.tolist(), init=np.exp(x0).tolist(), fitted=fitted.tolist(),
        rel_err=(fitted / true - 1).tolist(), n_iter=int(res.nit), n_eval=len(hist),
        message=str(res.message), hist=hist,
        train_rmse_init=float(np.sqrt(np.mean(rmse_t(init_rod, range(N_TRAIN)) ** 2))),
        train_rmse_fit=float(np.sqrt(np.mean(rmse_t(fit_rod, range(N_TRAIN)) ** 2))),
        test_rmse_init=float(np.sqrt(np.mean(rmse_t(init_rod, test) ** 2))),
        test_rmse_fit=float(np.sqrt(np.mean(rmse_t(fit_rod, test) ** 2))),
        test_rmse_t_fit=rmse_t(fit_rod, test).tolist(),
        test_rmse_t_init=rmse_t(init_rod, test).tolist(),
        EI_nl_ref=float(rod_ref.EI_nl),
    )
    print(json.dumps({k: v for k, v in r.items() if k not in ("hist", "test_rmse_t_fit", "test_rmse_t_init")}, indent=1))
    json.dump(r, open(RESULTS / f"calibrate_{cond}.json", "w"), indent=1)
    np.savez(RESULTS / f"reference_{cond}.npz", X_test=np.array(X_ref[N_TRAIN:]),
             P=np.array([p[0] for p in progs]), Rv=np.array([p[1] for p in progs]),
             q_init=np.asarray(s_init.q))


if __name__ == "__main__":
    main(sys.argv[1])
