"""Side-by-side replay of the baseline's and the hybrid's plans, `python replay_viz.py <cond> [task]`.

Picks the target where the two plans differ most (or `task`), re-runs the
reference with the target program and with each plan (cached for DisMech), and
writes
  figures/replay_<cond>.pdf|png  side (x-z) and top (x-y) views: target paths of
                                 the tracked nodes and the cable at the end, against
                                 each plan's replay
  figures/replay_<cond>.gif      the same as an animation, baseline | hybrid
"""

import json
import sys

from common import *  # noqa: F401,F403
from common import AQUA, BLUE, FIGS, GRAY, INK, ORANGE, RESULTS, TEXT_W, TRACKED, np, plt, save, sc

from matplotlib.animation import FuncAnimation, PillowWriter

from calibrate import N_CTRL, T_PROG, reference, trajectories
from plan import tasks

DT = 0.01
NODE_COLORS = [BLUE, ORANGE, AQUA]


def main(cond, task=None):
    rows = json.load(open(RESULTS / f"bench_{cond}.json"))
    get = {(r["task"], r["planner"]): r for r in rows}
    ids = sorted({r["task"] for r in rows})
    if task is None:
        task = max(ids, key=lambda t: get[t, "baseline"]["replayed_rmse"]
                   - get[t, "hybrid"]["replayed_rmse"])
    ref = reference(cond)
    cfg, _, s_init, _ = ref
    (_, P_true, Rv), = [t for t in tasks(s_init) if t[0] == task]
    n = int(round(T_PROG / cfg.dt))
    B = sc.bspline_basis(n, N_CTRL)
    ps = np.asarray(s_init.q[-3:])
    plans = {k: (ps + B @ np.concatenate([np.zeros((1, 3)), np.array(get[task, k]["ctrl"])], 0),
                 np.asarray(Rv)) for k in ("baseline", "hybrid")}
    X_tgt, X_b, X_h = trajectories(cond, [(P_true, np.asarray(Rv)), plans["baseline"],
                                          plans["hybrid"]], ref=ref)
    x0 = np.asarray(s_init.q).reshape(-1)[np.arange(len(s_init.q)) % 4 != 3].reshape(-1, 3)
    X_tgt, X_b, X_h = (np.concatenate([x0[None], X], 0) for X in (X_tgt, X_b, X_h))
    reps = dict(baseline=X_b, hybrid=X_h)
    names = dict(baseline="Baseline plan", hybrid="Hybrid plan")
    rmse = {k: 1e3 * get[task, k]["replayed_rmse"] for k in reps}

    # -- static figure: rows = side / top view, columns = planner
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_W * 0.62, 2.9), sharex=True,
                             gridspec_kw=dict(hspace=0.12, wspace=0.08))
    for j, k in enumerate(("baseline", "hybrid")):
        X = reps[k]
        for i, (ax, (a, b)) in enumerate(zip(axes[:, j], ((0, 2), (0, 1)))):
            ax.plot(X_tgt[-1, :, a], X_tgt[-1, :, b], color=GRAY, lw=3.0, alpha=0.6,
                    label="Target, $t$ = 1.5 s" if (i, j) == (0, 0) else None)
            ax.plot(X[-1, :, a], X[-1, :, b], color=INK, lw=1.0,
                    label="Replay, $t$ = 1.5 s" if (i, j) == (0, 0) else None)
            for node, c in zip(TRACKED, NODE_COLORS):
                ax.plot(X_tgt[:, node, a], X_tgt[:, node, b], color=GRAY, lw=2.2, alpha=0.5)
                ax.plot(X[:, node, a], X[:, node, b], color=c, lw=0.9,
                        label=f"Node {node}" if (i, j) == (0, 0) else None)
            ax.plot(X[-1, -1, a], X[-1, -1, b], "s", color=INK, ms=3)
            if j == 0:
                ax.set_ylabel(("$z$", "$y$")[i] + " [m]")
            else:
                ax.tick_params(labelleft=False)
        axes[0, j].set_title(f"{names[k]}: replayed RMSE {rmse[k]:.1f} mm", fontsize=7)
        axes[1, j].set_xlabel("$x$ [m]")
    allX = np.concatenate([X_tgt, X_b, X_h]).reshape(-1, 3)
    for i, b in enumerate((2, 1)):
        lo, hi = allX[:, b].min(), allX[:, b].max()
        pad = 0.06 * (hi - lo)
        for j in range(2):
            axes[i, j].set_ylim(lo - pad, hi + pad)
    fig.legend(loc="upper center", ncol=5, fontsize=6, bbox_to_anchor=(0.5, 1.04),
               handlelength=1.6)
    save(fig, f"replay_{cond}")

    # -- animation (3D, every 3rd frame)
    fig = plt.figure(figsize=(6.4, 3.0))
    axs = [fig.add_subplot(1, 2, j + 1, projection="3d") for j in range(2)]
    allX = np.concatenate([X_tgt, X_b, X_h]).reshape(-1, 3)
    mid, half = (allX.min(0) + allX.max(0)) / 2, (allX.max(0) - allX.min(0)).max() / 2
    lines = []
    for ax, k in zip(axs, ("baseline", "hybrid")):
        for setlim, m in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid):
            setlim(m - half, m + half)
        ax.view_init(elev=18, azim=-60)
        ax.set_title(f"{names[k]} ({rmse[k]:.1f} mm)", fontsize=8)
        ax.tick_params(labelsize=5)
        tgt, = ax.plot([], [], [], color=GRAY, lw=3, alpha=0.6)
        rep, = ax.plot([], [], [], color=INK, lw=1.2)
        pts = [ax.plot([], [], [], "o", color=c, ms=3)[0] for c in NODE_COLORS]
        lines.append((tgt, rep, pts, reps[k]))
    txt = fig.text(0.5, 0.03, "", ha="center", fontsize=8)

    def frame(f):
        for tgt, rep, pts, X in lines:
            tgt.set_data_3d(X_tgt[f, :, 0], X_tgt[f, :, 1], X_tgt[f, :, 2])
            rep.set_data_3d(X[f, :, 0], X[f, :, 1], X[f, :, 2])
            for p, node in zip(pts, TRACKED):
                p.set_data_3d(X[f, node:node + 1, 0], X[f, node:node + 1, 1], X[f, node:node + 1, 2])
        txt.set_text(f"t = {f * DT:.2f} s   (gray: target cable, black: replayed plan)")
        return []

    anim = FuncAnimation(fig, frame, frames=range(0, X_tgt.shape[0], 3))
    anim.save(FIGS / f"replay_{cond}.gif", writer=PillowWriter(fps=20), dpi=90)
    plt.close(fig)
    print(f"task {task}: baseline {rmse['baseline']:.2f} mm, hybrid {rmse['hybrid']:.2f} mm")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
