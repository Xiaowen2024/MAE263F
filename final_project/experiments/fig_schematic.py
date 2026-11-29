"""Fig. 1: schematic of the model (side view of the real rest shape + DOF detail)."""

from common import *  # noqa: F401,F403
from common import AQUA, BLUE, COL_W, GRAY, INK, ORANGE, TRACKED, np, plt, save, sc

from matplotlib.patches import FancyArrowPatch, Rectangle

from cable_twin.geometry import positions

cfg = sc.CableConfig()
rod, s0 = sc.make(cfg)
s_init, _ = sc.settle(cfg, rod, s0)
X = positions(np.asarray(s_init.q))
x, z = X[:, 0], X[:, 2]

fig = plt.figure(figsize=(COL_W, 1.95))
ax = fig.add_axes([0.0, 0.0, 0.66, 1.0])
ax.set_aspect("equal")
ax.axis("off")


def arrow(a, b, color=INK, lw=0.9, style="-|>", ms=6, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, **kw))


# clamp
ax.add_patch(Rectangle((-0.035, -0.03), 0.035, 0.06, facecolor="none", edgecolor=INK, hatch="////", lw=0.6))
ax.text(-0.018, 0.04, "clamp\n$\\mathbf{x}_0, \\mathbf{x}_1, \\theta^0$", ha="center", va="bottom", fontsize=6)
# cable
ax.plot(x, z, "-", color=INK, lw=1.3, zorder=2)
ax.plot(x, z, "o", color=INK, ms=2.2, zorder=3)
for i, c in zip(TRACKED, [BLUE, ORANGE, AQUA]):
    ax.plot(x[i], z[i], "o", ms=5, mfc="white", mec=c, mew=1.3, zorder=4)
ax.text(x[5] + 0.012, z[5], "tracked nodes", ha="left", va="center", fontsize=6)
# target path of the middle tracked node (illustrative)
tt = np.linspace(0, 1, 30)
ax.plot(x[10] - 0.05 + 0.1 * tt, z[10] - 0.012 - 0.03 * np.sin(np.pi * tt), ls="--", color=ORANGE, lw=0.8)
ax.text(x[10] + 0.06, z[10] - 0.02, "target path", color=INK, fontsize=6, va="top")
# gripper
gx, gz = x[-1], z[-1]
ax.add_patch(Rectangle((gx, gz - 0.018), 0.03, 0.036, facecolor="#eeeeee", edgecolor=INK, lw=0.6))
ax.text(gx + 0.015, gz + 0.025, "gripper $(\\mathbf{p}, \\mathbf{R})$\n$\\mathbf{x}_{N-2}, \\mathbf{x}_{N-1}, \\theta^{N-2}$",
        ha="center", va="bottom", fontsize=6)
# gravity
arrow((0.16, 0.02), (0.16, -0.03), color=GRAY)
ax.text(0.168, -0.005, "$\\mathbf{g}$", color=INK, fontsize=7)
# labels
ax.text(x[3] - 0.012, z[3], "$\\mathbf{x}_k$", fontsize=6, ha="right")
ax.set_xlim(-0.05, gx + 0.08)
ax.set_ylim(z.min() - 0.06, 0.1)

# detail of one edge: frame and twist angle
d = fig.add_axes([0.66, 0.08, 0.34, 0.84])
d.set_aspect("equal")
d.axis("off")
xa, xb = np.array([0.0, 0.0]), np.array([1.0, 0.25])
d.plot(*np.c_[xa, xb], "-", color=INK, lw=1.3)
d.plot(*np.c_[xa, xb], "o", color=INK, ms=3)
d.text(*(xa + [-0.05, -0.15]), "$\\mathbf{x}_k$", fontsize=7)
d.text(*(xb + [-0.05, -0.2]), "$\\mathbf{x}_{k+1}$", fontsize=7)
mid = (xa + xb) / 2
t = (xb - xa) / np.linalg.norm(xb - xa)
n = np.array([-t[1], t[0]])
th = np.deg2rad(-40)
m1 = np.cos(th) * n + np.sin(th) * (-t)   # drawn rotation, for illustration only
for v, c, lab, off in [(t * 0.3, INK, "$\\mathbf{t}^k$", (-0.02, 0.06)),
                       (n * 0.5, GRAY, "$\\mathbf{a}_1^k$", (-0.14, 0.0)),
                       (m1 * 0.5, BLUE, "$\\mathbf{m}_1^k$", (0.03, 0.0))]:
    d.add_patch(FancyArrowPatch(mid, mid + v, arrowstyle="-|>", mutation_scale=6, color=c, lw=0.9))
    d.text(*(mid + v + off), lab, fontsize=7, color=INK)
ang = np.linspace(np.arctan2(n[1], n[0]), np.arctan2(m1[1], m1[0]), 20)
d.plot(mid[0] + 0.25 * np.cos(ang), mid[1] + 0.25 * np.sin(ang), color=BLUE, lw=0.7)
d.text(mid[0] + 0.12, mid[1] + 0.3, "$\\theta^k$", fontsize=7)
d.text(0.5, -0.55, "edge $k$: reference frame\n($\\mathbf{a}_1, \\mathbf{a}_2$, time-parallel)\n"
       "material frame rotated by $\\theta^k$", ha="center", fontsize=5.8)
d.set_xlim(-0.2, 1.2)
d.set_ylim(-0.8, 0.8)
save(fig, "schematic")
