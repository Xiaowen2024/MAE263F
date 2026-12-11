"""Range of curvature and twist rate visited by the reference in each motion program.

The learned term is only constrained where the training data put the cable, so
this tells where the hybrid's constitutive law is interpolating and where it is
extrapolating. Output: results/strain_range_<cond>.json with, per program,
percentiles of |khat| [1/m] and |tauhat| [rad/m] over all interior nodes and steps.
"""

import json
import sys

from common import *  # noqa: F401,F403
from common import RESULTS, np, jax, jnp, sc

from calibrate import CONDITIONS, N_TRAIN, programs, reference, trajectories
from cable_twin import frame_util as fu
from cable_twin import sim
from cable_twin.boundary import bc_values, rotvec_to_matrix
from cable_twin.stepper import step
from plan import tasks


def strains(rod, s):
    """(|khat|, tauhat) at every interior node for state s."""
    t = fu.tangents(s.q)
    a2 = jnp.cross(t, s.a1)
    m1, m2 = fu.material_frame(s.a1, a2, s.q[3::4])
    kappa = fu.curvature(s.q, m1, m2)
    tau = jnp.diff(s.q[3::4]) + s.ref_twist
    khat = jnp.linalg.norm(kappa - rod.kappa_bar, axis=-1) / rod.voronoi_len
    return khat, (tau - rod.twist_bar) / rod.voronoi_len


def main(cond):
    cfg, rod, s_init, setup = reference(cond)
    opt = sc.options(cfg)

    @jax.jit
    def run(P, Rv):
        def body(s, cmd):
            p, r = cmd
            s = step(s, rod, bc_values(setup, s, p, rotvec_to_matrix(r)), setup.bc, opt)
            return s, strains(rod, s)
        return jax.lax.scan(body, s_init, (P, Rv))[1]

    pct = (50, 99, 100)

    def summary(k, tau):
        k, tau = np.abs(np.asarray(k)), np.abs(np.asarray(tau))
        return dict(khat=np.percentile(k, pct).tolist(), tauhat=np.percentile(tau, pct).tolist())

    def stats_many(progs):
        if CONDITIONS[cond][1] == "own":
            return [summary(*run(P, Rv)) for P, Rv in progs]
        _, k, tau = trajectories(cond, progs, ref=(cfg, rod, s_init, setup), strains=True)
        return [summary(ki, ti) for ki, ti in zip(k, tau)]

    progs = programs(s_init)
    out = dict(percentiles=[50, 99, 100], rest=dict(zip(("khat", "tauhat"),
               (np.abs(np.asarray(a)).max().tolist() for a in strains(rod, s_init)))))
    out["train"] = stats_many(progs[:N_TRAIN])
    tl = tasks(s_init) + tasks(s_init, ood=True)
    out["tasks"] = dict(zip((int(t[0]) for t in tl), stats_many([(P, Rv) for _, P, Rv in tl])))
    for k in ("khat", "tauhat"):
        tr = max(s[k][2] for s in out["train"])
        print(f"{k}: rest max {out['rest'][k]:.2f}, train max {tr:.2f}, task max "
              + ", ".join(f"{i}:{s[k][2]:.1f}" for i, s in out["tasks"].items()))
    json.dump(out, open(RESULTS / f"strain_range_{cond}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
