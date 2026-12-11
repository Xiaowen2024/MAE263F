"""V5: cable_twin against DisMech on the benchmark scene (all 10 calibration programs).

  (a) same dt (10 ms), same physics: cable_twin vs DisMech, matched and mismatch.
      Checks the adapter (clamp/gripper, frames, damping, quartic bending) and the
      gravity correction; differences left are the solvers' own (DisMech does not
      damp the edge angles, transports frames differently at the gripper).
  (b) DisMech at dt = 10 ms vs dt = 2.5 ms: the time-discretization error of the
      model step, i.e. the extra mismatch in the *_fine conditions.
Output: results/verify_dismech.json, figures/verify_dismech.
"""

import json

from common import *  # noqa: F401,F403
from common import BLUE, COL_W, GRAY, ORANGE, RESULTS, np, plt, save

from calibrate import programs, reference, trajectories

DT = 0.01


def rmse_t(A, B):
    return np.sqrt(np.mean(np.sum((np.asarray(A) - np.asarray(B)) ** 2, -1), axis=1))


def main():
    out = {}
    curves = {}
    for phys in ("matched", "mismatch"):
        own = reference(phys)
        dm = reference("dm_" + phys)
        dmf = reference("dm_" + phys + "_fine")
        progs = programs(own[2])
        X_own = trajectories(phys, progs, ref=own)
        X_dm = trajectories("dm_" + phys, progs, ref=dm)
        X_dmf = trajectories("dm_" + phys + "_fine", progs, ref=dmf)
        q_own, q_dm = np.asarray(own[2].q), np.asarray(dm[2].q)
        pos = np.arange(len(q_own)) % 4 != 3
        e_solver = np.array([rmse_t(a, b) for a, b in zip(X_own, X_dm)])
        e_dt = np.array([rmse_t(a, b) for a, b in zip(X_dm, X_dmf)])
        e_model = np.array([rmse_t(a, b) for a, b in zip(X_own, X_dmf)])
        out[phys] = dict(
            rest_max_dx=float(np.abs(q_own - q_dm)[pos].max()),
            rest_max_dx_fine=float(np.abs(q_own - np.asarray(dmf[2].q))[pos].max()),
            solver_rmse=float(np.sqrt(np.mean(e_solver**2))), solver_max=float(e_solver.max()),
            dt_rmse=float(np.sqrt(np.mean(e_dt**2))), dt_max=float(e_dt.max()),
            model_vs_fine_rmse=float(np.sqrt(np.mean(e_model**2))),
            model_vs_fine_per_prog=np.sqrt(np.mean(e_model**2, 1)).tolist())
        curves[phys] = (e_solver, e_dt)
        print(phys, json.dumps(out[phys], indent=1), flush=True)
    json.dump(out, open(RESULTS / "verify_dismech.json", "w"), indent=1)
    np.savez(RESULTS / "verify_dismech.npz", **{f"{p}_{k}": v for p, c in curves.items()
                                                for k, v in zip(("solver", "dt"), c)})

    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.7), gridspec_kw=dict(wspace=0.5))
    for phys, c, ls in (("matched", BLUE, "-"), ("mismatch", ORANGE, "--")):
        e_solver, e_dt = curves[phys]
        t = DT * np.arange(1, e_solver.shape[1] + 1)
        a.semilogy(t, 1e6 * np.sqrt(np.mean(e_solver**2, 0)), color=c, ls=ls, label=phys.capitalize())
        b.semilogy(t, 1e3 * np.sqrt(np.mean(e_dt**2, 0)), color=c, ls=ls, label=phys.capitalize())
    a.set_ylabel(r"This solver vs DisMech [$\mu$m]")
    b.set_ylabel(r"$\Delta t$ = 10 vs 2.5 ms [mm]")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for ax, ticks in ((a, [0.03, 0.1, 0.3, 1]), (b, [0.5, 1, 2, 5])):
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in (a, b):
        ax.set_xlabel("Time $t$ [s]")
    a.legend(loc="lower right", handlelength=1.8)
    save(fig, "verify_dismech")


if __name__ == "__main__":
    main()
