"""Figures for the preliminary results, from the saved results/*.json|npz."""

import json
import sys

from common import *  # noqa: F401,F403
from common import (AQUA, BLUE, COL_W, GRAY, INK, ORANGE, RESULTS, TRACKED, np, plt, save)

from cable_twin.geometry import positions
from calibrate import N_TRAIN

DT = 0.01


def fig_hw3():
    """Tip height, homework 3 solver vs this solver, and their distance."""
    d = np.load(RESULTS / "verify_hw3.npz")
    t, ref, ours, err = d["t"], d["ref"], d["ours"], d["err"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 2.2), sharex=True,
                               gridspec_kw=dict(height_ratios=[2, 1], hspace=0.12))
    a.plot(t, 1e3 * ref[:, 2], color=GRAY, lw=3.0, label="Homework 3 solver")
    a.plot(t, 1e3 * ours[:, 2], color=BLUE, lw=1.2, ls="--", label="This work (JAX)")
    a.set_ylabel("Tip height $z_{N-1}$ [mm]")
    a.legend(loc="upper right", ncol=2)
    b.semilogy(t, err, color=ORANGE, lw=1.0)
    b.set_xlabel("Time $t$ [s]")
    b.set_ylabel("Tip distance [m]")
    save(fig, "verify_hw3")


def _log_ticks(ax, xt, yt=None):
    from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    ax.xaxis.set_major_locator(FixedLocator(xt))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(fmt)
    if yt is not None:
        ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(fmt)


def fig_convergence():
    v = np.load(RESULTS / "verify_convergence.npz")
    dts, e = 1e3 * v["dts"], 1e3 * v["err_dt"]
    ne = v["nvs"][:-1] - 1
    er, em = 1e3 * v["e_rest"], 1e3 * v["e_move"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.8), gridspec_kw=dict(wspace=0.45))
    a.loglog(dts, e, "o-", color=BLUE, ms=3.5, label="Implicit Euler")
    a.loglog(dts, e[0] * dts / dts[0], color=GRAY, ls=":", lw=1.0, label="slope 1")
    a.set_xlabel(r"Time step $\Delta t$ [ms]")
    a.set_ylabel("Max node error at $t$=1 s [mm]")
    a.legend(loc="upper left", handlelength=1.5)
    _log_ticks(a, [2.5, 5, 10, 20, 40], [2, 5, 10, 20])
    b.loglog(ne, er, "o-", color=BLUE, ms=3.5, label="At rest")
    b.loglog(ne, em, "s--", color=ORANGE, ms=3.5, label="After motion")
    b.loglog(ne, er[0] * ne[0] / ne, color=GRAY, ls=":", lw=1.0, label="slope $-1$")
    b.loglog(ne, er[0] * (ne[0] / ne) ** 2, color=GRAY, ls="-.", lw=0.8, label="slope $-2$")
    b.set_xlabel("Edges $N-1$ [-]")
    b.set_ylabel("Mid-point error [mm]")
    b.legend(loc="lower left", handlelength=1.8, fontsize=6)
    _log_ticks(b, [10, 20, 40, 80], [0.1, 1, 10])
    save(fig, "verify_convergence")


def fig_rollout():
    """3D snapshots of a held-out motion program (matched reference)."""
    d = np.load(RESULTS / "reference_matched.npz")
    X = d["X_test"][0]                       # (T, nv, 3)
    X = np.concatenate([positions(d["q_init"])[None], X], 0)
    P = np.concatenate([X[:1, -1], d["P"][N_TRAIN]], 0)
    t = DT * np.arange(X.shape[0])
    fig = plt.figure(figsize=(COL_W, 2.3))
    ax = fig.add_axes([0.0, 0.0, 0.86, 1.0], projection="3d")
    snaps = [0, 50, 100, 150]
    shades = ["#c9c9c9", "#a0a0a0", "#6e6e6e", INK]
    for k, col in zip(snaps, shades):
        ax.plot(X[k, :, 0], X[k, :, 1], X[k, :, 2], "-", color=col, lw=1.4)
        ax.plot(X[k, list(TRACKED), 0], X[k, list(TRACKED), 1], X[k, list(TRACKED), 2], "o",
                color=col, ms=2.5)
    for j, (i, c) in enumerate(zip(TRACKED, [BLUE, ORANGE, AQUA])):
        ax.plot(X[:, i, 0], X[:, i, 1], X[:, i, 2], color=c, lw=0.9, ls="--",
                label=f"node {i} path")
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color=GRAY, lw=1.0, ls=":", label="gripper path")
    ax.plot([0], [0], [0], "ks", ms=3)
    ax.set_xlabel("$x$ [m]", labelpad=-6)
    ax.set_ylabel("$y$ [m]", labelpad=-6)
    ax.set_zlabel("")
    fig.text(0.785, 0.55, "$z$ [m]", rotation=90, ha="center", va="center", fontsize=8)
    ax.set_box_aspect(None, zoom=0.85)
    ax.tick_params(pad=-3, labelsize=6)
    ax.view_init(elev=18, azim=-60)
    lo, hi = X.reshape(-1, 3).min(0), X.reshape(-1, 3).max(0)
    mid, half = (lo + hi) / 2, (hi - lo).max() / 2
    for setlim, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
        setlim(m - half, m + half)
    from matplotlib.ticker import MultipleLocator
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MultipleLocator(0.1))
    ax.legend(loc="upper left", fontsize=6, ncol=2, bbox_to_anchor=(0.0, 1.02))

    save(fig, "rollout")


def fig_calibration():
    m = json.load(open(RESULTS / "calibrate_matched.json"))
    s = json.load(open(RESULTS / "calibrate_mismatch.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.75), gridspec_kw=dict(wspace=0.45))
    for r, c, ls, lab in [(m, BLUE, "-", "Matched"), (s, ORANGE, "--", "Mismatch")]:
        # best-so-far: rejected line-search probes (incl. one with a non-converged
        # rollout at 66 x EI in the mismatch run) are not progress of the fit
        rm = 1e3 * np.sqrt(np.minimum.accumulate([h["loss"] for h in r["hist"]]))
        a.semilogy(np.arange(1, len(rm) + 1), rm, color=c, ls=ls, label=lab)
        T = np.array(r["test_rmse_t_fit"])
        t = DT * np.arange(1, T.shape[1] + 1)
        b.semilogy(t, 1e3 * np.sqrt(np.mean(T**2, 0)), color=c, ls=ls, label=lab + ", fitted")
    T0 = np.array(s["test_rmse_t_init"])
    b.semilogy(t, 1e3 * np.sqrt(np.mean(T0**2, 0)), color=GRAY, ls=":", label="Mismatch, initial guess")
    a.set_xlabel("Function evaluation [-]")
    a.set_ylabel("Best train RMSE [mm]")
    a.legend(loc="center right", handlelength=1.8)
    b.set_xlabel("Time $t$ [s]")
    b.set_ylabel("Held-out RMSE [mm]")
    b.legend(loc="center right", handlelength=1.8, fontsize=6)
    save(fig, "calibration")


def fig_planning():
    rows = json.load(open(RESULTS / "plan_mismatch.json"))
    tasks = sorted({r["task"] for r in rows})
    fig, ax = plt.subplots(figsize=(COL_W, 1.6))
    x = np.arange(len(tasks))
    w = 0.2
    get = lambda p, k: np.array([1e3 * next(r[k] for r in rows if r["task"] == t and r["planner"] == p)
                                 for t in tasks])
    bars = [("oracle", "predicted_rmse", BLUE, None, "Oracle, predicted"),
            ("oracle", "replayed_rmse", BLUE, "////", "Oracle, replayed"),
            ("baseline", "predicted_rmse", ORANGE, None, "Baseline, predicted"),
            ("baseline", "replayed_rmse", ORANGE, "////", "Baseline, replayed")]
    for j, (p, k, c, h, lab) in enumerate(bars):
        ax.bar(x + (j - 1.5) * w, get(p, k), w * 0.9, color=c if h is None else "white",
               edgecolor=c, hatch=h, lw=0.8, label=lab)
    idle = get("oracle", "idle_rmse")
    top = 18.0
    for xi, v in zip(x, idle):
        ax.text(xi, top * 0.97, f"held still:\n{v:.0f} mm", ha="center", va="top", fontsize=5.5,
                color="#555555")
    ax.set_ylim(0, top)
    ax.set_xticks(x, [f"Task {i+1}" for i in range(len(tasks))])
    ax.set_ylabel("Tracking RMSE [mm]")
    ax.set_xlabel("Held-out target")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, 1.32), handlelength=1.6)
    save(fig, "planning")


def fig_hybrid(cond="mismatch"):
    """Constitutive laws of the three models, and held-out error over time."""
    h = json.load(open(RESULTS / f"hybrid_{cond}.json"))
    c = json.load(open(RESULTS / f"calibrate_{cond}.json"))
    L = h["laws"]
    fig, (a, b, d) = plt.subplots(1, 3, figsize=(7.0, 1.75), gridspec_kw=dict(wspace=0.38))
    style = [("reference", GRAY, "-", 3.0, "Reference (true)"),
             ("baseline", ORANGE, "--", 1.2, "Baseline"),
             ("hybrid", BLUE, "-", 1.2, "Hybrid")]
    for k, col, ls, lw, lab in style:
        a.plot(L[k]["k"], 1e3 * np.array(L[k]["M"]), color=col, ls=ls, lw=lw, label=lab)
        b.plot(L[k]["tau"], 1e3 * np.array(L[k]["T"]), color=col, ls=ls, lw=lw, label=lab)
    rng = json.load(open(RESULTS / f"strain_range_{cond}.json"))["train"]
    for ax, key in ((a, "khat"), (b, "tauhat")):     # strains covered by the training data
        ax.axvspan(0, max(r[key][2] for r in rng), color="#eeeeee", zorder=0, lw=0)
    b.text(0.4, 0.95, "range in\ntraining data", transform=b.get_xaxis_transform(), fontsize=6,
           color="#555555", va="top")
    a.set_xlabel(r"Curvature $|\hat\kappa|$ [1/m]")
    a.set_ylabel("Bending moment [mN m]")
    a.legend(loc="upper left", handlelength=1.8, fontsize=6)
    b.set_xlabel(r"Twist rate $\hat\tau$ [rad/m]")
    b.set_ylabel("Torque [mN m]")
    t = DT * np.arange(1, len(h["test_rmse_t"][0]) + 1)
    for T, col, ls, lab in [(c["test_rmse_t_fit"], ORANGE, "--", "Baseline"),
                            (h["test_rmse_t"], BLUE, "-", "Hybrid")]:
        d.semilogy(t, 1e3 * np.sqrt(np.mean(np.array(T) ** 2, 0)), color=col, ls=ls, label=lab)
    d.set_xlabel("Time $t$ [s]")
    d.set_ylabel("Held-out RMSE [mm]")
    d.legend(loc="lower right", handlelength=1.8)
    save(fig, "hybrid" if cond == "mismatch" else f"hybrid_{cond}")


def fig_benchmark(cond="mismatch"):
    """Benchmark: replayed (bars) and predicted (ticks) RMSE per target."""
    from plan import TOL
    sets = [(f"bench_{cond}.json", "Held-out targets")]
    if (RESULTS / f"bench_{cond}_ood.json").exists():
        sets.append((f"bench_{cond}_ood.json", "Larger rolls than in training"))
    rows = [json.load(open(RESULTS / f)) for f, _ in sets]
    ntask = [len({r["task"] for r in rr}) for rr in rows]
    fig, axes = plt.subplots(1, len(sets), figsize=(7.0, 1.7), sharey=True, squeeze=False,
                             gridspec_kw=dict(width_ratios=ntask, wspace=0.05))
    planners = [("oracle", GRAY, "Oracle"), ("baseline", ORANGE, "Baseline"),
                ("hybrid", BLUE, "Hybrid")]
    w = 0.27
    for ax, rr, (_, title) in zip(axes[0], rows, sets):
        tasks = sorted({r["task"] for r in rr})
        x = np.arange(len(tasks))
        for j, (p, c, lab) in enumerate(planners):
            get = lambda k: np.array([1e3 * next(r[k] for r in rr if r["task"] == t and r["planner"] == p)
                                      for t in tasks])
            xs = x + (j - 1) * w
            ax.bar(xs, get("replayed_rmse"), w * 0.9, color=c, lw=0, label=lab + ", replayed")
            ax.scatter(xs, get("predicted_rmse"), marker="_", s=40, color=INK, lw=1.0, zorder=3,
                       label="Predicted by own model" if j == 0 else None)
        ax.axhline(1e3 * TOL, color=INK, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(0.5, 200)
        ax.set_axisbelow(True)
        ax.set_xticks(x, [str(i + 1) for i in range(len(tasks))])
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("Target")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Tracking RMSE [mm]")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axes[0, 0].yaxis.set_major_locator(FixedLocator([1, 5, 10, 100]))
    axes[0, 0].yaxis.set_minor_locator(NullLocator())
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0, 0].legend(ncol=4, fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 1.3),
                      handlelength=1.4)
    save(fig, "benchmark" if cond == "mismatch" else f"benchmark_{cond}")


if __name__ == "__main__":
    # name or name:condition, e.g. hybrid:dm_mismatch_fine
    for arg in sys.argv[1:] or ["hw3", "convergence", "rollout", "calibration", "planning"]:
        name, *cond = arg.split(":")
        globals()[f"fig_{name}"](*cond)
