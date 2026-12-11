"""R3: fit the hybrid model (calibrated DER + learned energy term).

Same data, split, loss and optimizer as calibrate.py; the hybrid starts from the
calibrated baseline (its learned term starts at zero, so its initial loss equals
the baseline's) and fits the network weights jointly with log(EI, GJ, c).
Run after `calibrate.py <cond>`.

Outputs: results/hybrid_<cond>.json (errors, fitted physics, learned
constitutive laws) and results/hybrid_<cond>.npz (weights).
"""

import json
import sys
import time

from common import *  # noqa: F401,F403
from common import RESULTS, np, jax, jnp

from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

from calibrate import N_TRAIN, N_TEST, KAPPA_C, node_traj, programs, reference, trajectories
from cable_twin import learned, sim

HIDDEN = (16, 16)
REG = 1e-9        # weight decay on the network's weight matrices [m^2]
MAX_IT = 40      # L-BFGS-B iterations per round
ROUNDS = 4       # restarts from the best point so far (clears a stale curvature memory)


def load_hybrid(cond, rod_ref):
    """The fitted hybrid RodParams for condition cond."""
    d = np.load(RESULTS / f"hybrid_{cond}.npz")
    _, unravel = ravel_pytree(learned.init_mlp(0, HIDDEN))
    EI, GJ, c = np.exp(d["x"][:3])
    return rod_ref._replace(EI_nl=0.0, EI=EI, GJ=GJ, damping=c, corr=unravel(jnp.asarray(d["x"][3:])))


def laws(rod, k=np.linspace(0, 30, 61), tau=np.linspace(0, 15, 61)):
    """Bending moment M(k) [N m] and torque T(tau) of a model's energy density."""
    def psi(kk, tt):
        e = 0.5 * rod.EI * kk**2 + 0.5 * rod.GJ * tt**2 + 0.25 * rod.EI_nl * kk**4
        if rod.corr is not None:
            e = e + learned.density(rod.corr, jnp.array([kk, 0.0]), tt)
        return e
    M = jax.vmap(jax.grad(psi, 0), (0, None))(jnp.asarray(k), 0.0)
    T = jax.vmap(jax.grad(psi, 1), (None, 0))(0.0, jnp.asarray(tau))
    return dict(k=k.tolist(), M=np.asarray(M).tolist(), tau=tau.tolist(), T=np.asarray(T).tolist())


def main(cond):
    cfg, rod_ref, s_init, setup = reference(cond)
    opt = sc.options(cfg)
    progs = programs(s_init)
    roll_info = jax.jit(lambda rod, P, Rv: sim.rollout_with_info(s_init, rod, P, Rv, setup, opt))

    def checked(rod, P, Rv):
        _, qs, (ok, _, _) = roll_info(rod, P, Rv)
        assert bool(np.all(ok)), "Newton did not converge in a rollout"
        return np.asarray(node_traj(qs))

    X_ref = trajectories(cond, progs, ref=(cfg, rod_ref, s_init, setup))

    cal = json.load(open(RESULTS / f"calibrate_{cond}.json"))
    names = ("EI", "GJ", "damping")
    true = np.array([float(getattr(rod_ref, k)) for k in names])
    w0 = learned.init_mlp(0, HIDDEN)
    flat0, unravel = ravel_pytree(w0)
    x0 = np.concatenate([np.log(cal["fitted"]), np.asarray(flat0)])
    rod_base = rod_ref._replace(EI_nl=0.0)

    def model(x):
        p = jnp.exp(x[:3])
        return rod_base._replace(EI=p[0], GJ=p[1], damping=p[2], corr=unravel(x[3:]))

    def loss_one(x, P, Rv, X):
        X_m = node_traj(sim.rollout(s_init, model(x), P, Rv, setup, opt)[1])
        return jnp.mean(jnp.sum((X_m - X) ** 2, -1))

    vg = jax.jit(jax.value_and_grad(loss_one))
    reg = jax.jit(jax.value_and_grad(lambda x: REG * learned.l2(unravel(x[3:]))))
    train = list(zip(progs[:N_TRAIN], X_ref[:N_TRAIN]))
    hist = []

    def fun(x):
        v, g = reg(jnp.asarray(x))
        v, g = float(v), np.asarray(g).copy()
        fit = 0.0
        for (P, Rv), X in train:
            vi, gi = vg(jnp.asarray(x), P, Rv, X)
            fit += float(vi) / N_TRAIN
            g += np.asarray(gi) / N_TRAIN
        v += fit
        if not np.isfinite(v):           # failed Newton solve: reject the probe
            return 1e3, np.zeros_like(x)
        hist.append(dict(loss=v, fit=fit, params=np.exp(x[:3]).tolist(), t=time.time() - t0))
        print(cond, len(hist), f"rmse {1e3*np.sqrt(fit):.3f} mm", np.exp(x[:3]) / true,
              f"{time.time()-t0:.0f}s", flush=True)
        return v, g

    t0 = time.time()
    # The physical log-parameters and the 337 weights are scaled very differently,
    # and L-BFGS can stall with a stale curvature estimate. Restart from the best
    # point found so far until a round improves the loss by less than 1%.
    best = dict(v=np.inf, x=x0)
    fun_raw = fun

    def fun(x):
        v, g = fun_raw(x)
        if v < best["v"]:
            best.update(v=v, x=np.array(x))
        return v, g

    rounds = []
    for _ in range(ROUNDS):
        v_start = best["v"]
        res = minimize(fun, best["x"], jac=True, method="L-BFGS-B",
                       options=dict(maxiter=MAX_IT, maxfun=2 * MAX_IT, ftol=1e-12, gtol=1e-12))
        rounds.append(dict(n_iter=int(res.nit), message=str(res.message), loss=best["v"]))
        print(f"round {len(rounds)}: {res.message}, best rmse "
              f"{1e3*np.sqrt(best['v']):.3f} mm", flush=True)
        if best["v"] > 0.99 * v_start:
            break
    x_fit = best["x"]
    np.savez(RESULTS / f"hybrid_{cond}.npz", x=x_fit, hidden=np.array(HIDDEN))

    def rmse_t(rod, idx):
        out = []
        for i in idx:
            X_m = checked(rod, *progs[i])
            out.append(np.sqrt(np.mean(np.sum((X_m - X_ref[i]) ** 2, -1), axis=1)))
        return np.array(out)

    test = range(N_TRAIN, N_TRAIN + N_TEST)
    hyb = model(x_fit)
    base = rod_base._replace(EI=cal["fitted"][0], GJ=cal["fitted"][1], damping=cal["fitted"][2])
    r_test = rmse_t(hyb, test)
    r = dict(
        cond=cond, names=names, true=true.tolist(), fitted=np.exp(x_fit[:3]).tolist(),
        n_weights=int(flat0.size), n_iter=sum(r["n_iter"] for r in rounds), n_eval=len(hist), rounds=rounds,
        message=rounds[-1]["message"],
        time=time.time() - t0, hist=hist,
        train_rmse=float(np.sqrt(np.mean(rmse_t(hyb, range(N_TRAIN)) ** 2))),
        test_rmse=float(np.sqrt(np.mean(r_test ** 2))),
        test_rmse_per_prog=np.sqrt(np.mean(r_test ** 2, axis=1)).tolist(),
        test_rmse_t=r_test.tolist(),
        base_train_rmse=cal["train_rmse_fit"], base_test_rmse=cal["test_rmse_fit"],
        laws=dict(reference=laws(rod_ref), baseline=laws(base), hybrid=laws(hyb)),
        kappa_c=KAPPA_C,
    )
    print(json.dumps({k: v for k, v in r.items() if k not in ("hist", "test_rmse_t", "laws")}, indent=1))
    json.dump(r, open(RESULTS / f"hybrid_{cond}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
