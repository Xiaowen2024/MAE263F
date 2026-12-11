"""DisMech reference simulator for the benchmark scene (runs in the DisMech environment).

    ~/.conda-envs/dismech/bin/python -I dismech_ref.py <in.npz> <out.npz>

Independent of cable_twin: only NumPy and dismech-python (commit 3d83a30, cloned
to ../external/dismech-python). The JAX side (dismech_bridge.py) writes the
input file and reads the output; this script has no JAX dependency.

Scene: same cable, clamp and gripper as cable_twin.scenario / boundary.
  * Clamp: nodes 0, 1 and the angle of edge 0 fixed.
  * Gripper: nodes N-2, N-1 and the angle of edge N-2 prescribed every step from
    the pose (p, R): x_{N-1} = p, x_{N-2} = p - l R t0, m1^{N-2} = R m1_0. DisMech
    has no prescribed-motion API, so (as in its own examples) the constrained DOFs
    of the state are overwritten before each step; the reference frames of the
    edges whose tangent changed are transported with the state so they stay
    adapted, and the reference twist is recomputed.
  * Initial frame: DisMech picks a1 = t x y for the straight rod, cable_twin picks
    a1 = t x (-z). The input's a1_0 (cable_twin's) is written into the DisMech
    state before the springs record their natural strains, so the gripper's
    reference director m1_0 is the same in both codes.

Differences from cable_twin that are kept (they are part of the reference):
  * Damping: DisMech applies -0.005 eta u on rod node DOFs only. eta is chosen
    so 0.005 eta = c m_node, which equals cable_twin's -c M u on every free node;
    the edge angles are not damped in DisMech (they are in cable_twin).
  * Its own bending/twisting Hessians, Newton iteration, and frame update.
Corrections to DisMech:
  * Gravity: at commit 3d83a30, TimeStepper._compute_forces_and_jacobian
    subtracts the gravity force twice. The factor is measured at start-up and g
    is divided by it, so the reference has the intended weight (checked below).
  * Quartic bending (mismatch): QuarticBendEnergy adds 1/4 EI_nl |dkappa|^4 / l^3,
    the same law as cable_twin.elastics, using DisMech's own curvature gradients
    and Hessians.

Input npz:  cfg (dict as 0-d object array), a1_0 (ne,3), settle_P (Ts,3),
            P (n,T,3), Rv (n,T,3) gripper commands per model step.
Output npz: X (n,T,nv,3) node positions per model step, kappa (n,T,nv-2,2) and
            tau (n,T,nv-2) material strains, ok (n,), max_iter (n,),
            q_rest (4nv-1,) a1_rest (ne,3) ref_twist_rest (nv-2,) in cable_twin's
            layout, gravity_factor, time.
"""

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
from dismech import (BEND, Environment, GeomParams, Geometry, ImplicitEulerTimeStepper, Material,
                     SimParams, SoftRobot)
from dismech.elastics import BendEnergy
from dismech.elastics.twist_energy import TwistEnergy

DAMP_FACTOR = 0.005          # hard-coded in dismech.external_forces.damping for rods
MAX_SPLIT = 3                # at most 3 halvings of a failing step (dt/8)


class QuarticBendEnergy(BendEnergy):
    """Linear bending + 1/4 EI_nl |kappa - kappa_bar|^4 / l^3 (summed over springs)."""

    def __init__(self, springs, initial_state, EI_nl):
        super().__init__(springs, initial_state)
        self.K_nl = EI_nl / springs.voronoi_len ** 3

    def get_energy_linear_elastic(self, state, output_scalar=True):
        E = super().get_energy_linear_elastic(state, output_scalar=False)
        d = self._get_del_strain(state)
        E_nl = 0.25 * self.K_nl * np.sum(d**2, axis=1) ** 2
        E = np.sum(E, axis=1) + E_nl
        return np.sum(E) if output_scalar else E

    def grad_hess_energy_linear_elastic(self, state, sparse=False):
        assert not sparse
        F, J = super().grad_hess_energy_linear_elastic(state, sparse)
        d = self._get_del_strain(state)                       # (n, 2)
        gk, hk = self.grad_hess_strain(state)
        gk = gk.reshape(-1, gk.shape[1], 2)                   # (n, 11, 2)
        hk = hk.reshape(-1, hk.shape[1], hk.shape[2], 2)      # (n, 11, 11, 2)
        s = np.sum(d**2, axis=1)
        dE = (self.K_nl * s)[:, None] * d                     # dE/dkappa_c
        d2E = self.K_nl[:, None, None] * (s[:, None, None] * np.eye(2)
                                          + 2.0 * d[:, :, None] * d[:, None, :])
        grad = np.einsum("nc,nic->ni", dE, gk)
        hess = (np.einsum("nc,nijc->nij", dE, hk)
                + np.einsum("nic,ncd,njd->nij", gk, d2E, gk))
        grad *= self._sign_grad
        hess *= self._sign_hess
        np.add.at(F, self._springs.ind, -grad)
        np.add.at(J, (self._springs.ind[:, :, None], self._springs.ind[:, None, :]), -hess)
        return F, J


# ---------------------------------------------------------------------------
# small vector helpers (same formulas as cable_twin.frame_util)
# ---------------------------------------------------------------------------

def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _transport(u, t1, t2):
    b = np.cross(t1, t2)
    c = np.sum(t1 * t2, -1)[..., None]
    return c * u + np.cross(b, u) + (np.sum(b * u, -1)[..., None] / (1.0 + c)) * b


def _project(d, t):
    return _unit(d - np.sum(d * t, -1)[..., None] * t)


def _signed_angle(u, v, n):
    return np.arctan2(np.dot(np.cross(u, v), _unit(n)), np.dot(u, v))


def rotvec_to_matrix(r):
    th = np.linalg.norm(r)
    K = np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])
    if th < 1e-6:
        return np.eye(3) + (1 - th**2 / 6) * K + (0.5 - th**2 / 24) * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K


# ---------------------------------------------------------------------------
# the scene
# ---------------------------------------------------------------------------

class Scene:
    def __init__(self, cfg, a1_0):
        self.cfg = cfg
        self.a1_0 = np.asarray(a1_0)
        self.n_split = 0
        self._half = None
        nv, L = int(cfg["nv"]), float(cfg["length"])
        self.nv, self.ne = nv, nv - 1
        self.dt = float(cfg["dt"]) / int(cfg["substeps"])
        nodes = np.stack([np.linspace(0, L, nv), np.zeros(nv), np.zeros(nv)], 1)
        edges = np.stack([np.arange(nv - 1), np.arange(1, nv)], 1)
        geo = Geometry(nodes, edges, np.empty((0, 3), dtype=int), plot_from_txt=False)
        geom = GeomParams(rod_r0=float(cfg["radius"]), shell_h=0.0)
        mat = Material(density=float(cfg["rho"]), youngs_rod=float(cfg["E"]), youngs_shell=0.0,
                       poisson_rod=float(cfg["nu"]), poisson_shell=0.0)
        # DisMech's own Wolfe line search (merit |F|^2), on from the first iteration:
        # plain Newton diverges on some gripper steps (no predictor in DisMech).
        sim = SimParams(static_sim=False, two_d_sim=False, use_mid_edge=False,
                        use_line_search=True, line_search_iters=0, log_data=False, log_step=1,
                        show_floor=False, dt=self.dt, max_iter=100, total_time=1.0,
                        plot_step=1, tol=float(cfg["tol"]), ftol=1e-30, dtol=1e-30)
        self.env = Environment()
        self.g = np.array([0.0, 0.0, -9.81])
        self.env.add_force("gravity", g=self.g.copy())
        self.env.add_force("damping", eta=0.0)
        robot = SoftRobot(geom, mat, geo, sim, self.env)

        # cable_twin's initial reference frame (theta = 0 everywhere)
        a1 = np.asarray(a1_0, dtype=float)
        t = _unit(nodes[1:] - nodes[:-1])
        a2 = np.cross(t, a1)
        q = robot.state.q
        m1, m2 = robot.compute_material_directors(q, a1, a2)
        ref_twist = robot.compute_reference_twist(robot.twist_springs, q, a1,
                                                  np.zeros(nv - 2))
        robot = robot.update(a1=a1, a2=a2, m1=m1, m2=m2, ref_twist=ref_twist)
        self.stepper = ImplicitEulerTimeStepper(robot, min_force=0.0)
        if float(cfg["EI_nl"]) > 0:
            self.stepper.elastic_energies[BEND] = QuarticBendEnergy(
                robot.bend_springs, robot.state, float(cfg["EI_nl"]))

        # node mass of an interior node -> eta for mass-proportional damping
        self.m_node = robot.mass_matrix[3 * 2]
        self.gravity_factor = self._gravity_factor(robot)
        self.env.g = self.g / self.gravity_factor

        robot = robot.fix_nodes([0, 1]).fix_nodes([nv - 2, nv - 1])
        self.robot0 = robot
        # gripper reference pose (straight rod, theta = 0)
        self.t0 = t[-1]
        self.m1_0 = a1[-1]
        self.l_last = np.linalg.norm(nodes[-1] - nodes[-2])

    def _gravity_factor(self, robot):
        """Gravity residual at a free node of the straight rod, in units of m g."""
        q = robot.state.q.copy()
        F = np.zeros(robot.n_dof)
        J = np.zeros((robot.n_dof, robot.n_dof))
        F, _ = self.stepper._compute_forces_and_jacobian(F, J, robot, q, np.zeros_like(q), True)
        k = 3 * 5 + 2
        return float(F[k] / (robot.mass_matrix[k] * -self.g[2]))

    def set_damping(self, c):
        self.c = c
        self.env.eta = c * self.m_node / DAMP_FACTOR
        if getattr(self, "_half", None) is not None:
            self._half.set_damping(c)

    # -- fallback for the rare step on which DisMech's Newton fails ------------
    # DisMech starts Newton from the previous configuration (no predictor). On a
    # fast gripper step it can hit its iteration limit; that step is then redone
    # as two steps of dt/2 (recursively, at most MAX_SPLIT levels), with the
    # gripper command interpolated linearly. Physics and discretization are
    # unchanged except for the local time step; every refinement is counted.
    def half(self):
        if getattr(self, "_half", None) is None:
            cfg = dict(self.cfg, substeps=2 * int(self.cfg["substeps"]))
            self._half = Scene(cfg, self.a1_0)
            self._half.set_damping(self.c)
        return self._half

    def transfer(self, robot):
        """The same state on this scene's robot (its time step)."""
        st = robot.state
        return self.robot0.update(q=st.q.copy(), u=st.u.copy(), a=st.a.copy(), a1=st.a1.copy(),
                                  a2=st.a2.copy(), m1=st.m1.copy(), m2=st.m2.copy(),
                                  ref_twist=st.ref_twist.copy())

    def advance(self, robot, p0, r0, p1, r1, depth=0):
        """One step of this scene's dt from command (p0, r0) to (p1, r1)."""
        try:
            return self.step(robot, p1, rotvec_to_matrix(r1))
        except ValueError:
            if depth >= MAX_SPLIT:
                raise
            h = self.half()
            pm, rm = 0.5 * (p0 + p1), 0.5 * (r0 + r1)
            rh = h.advance(h.transfer(robot), p0, r0, pm, rm, depth + 1)
            rh = h.advance(rh, pm, rm, p1, r1, depth + 1)
            self.n_split += 1
            return self.transfer(rh)

    def impose_gripper(self, robot, p, R):
        nv = self.nv
        st = robot.state
        q = st.q.copy()
        x = q[:3 * nv].reshape(nv, 3)
        t_old = _unit(x[1:] - x[:-1])
        t_new_last = R @ self.t0
        x[-1] = p
        x[-2] = p - self.l_last * t_new_last
        q[:3 * nv] = x.ravel()
        t_new = _unit(x[1:] - x[:-1])
        a1 = _project(_transport(st.a1, t_old, t_new), t_new)
        th_prev = q[3 * nv + self.ne - 1]
        d = _signed_angle(a1[-1], R @ self.m1_0, t_new[-1]) - th_prev
        q[3 * nv + self.ne - 1] = th_prev + np.arctan2(np.sin(d), np.cos(d))
        a2 = np.cross(t_new, a1)
        m1, m2 = robot.compute_material_directors(q, a1, a2)
        ref_twist = robot.compute_reference_twist(robot.twist_springs, q, a1, st.ref_twist)
        return robot.update(q=q, a1=a1, a2=a2, m1=m1, m2=m2, ref_twist=ref_twist)

    def step(self, robot, p, R):
        robot = self.impose_gripper(robot, p, R)
        robot, _, _ = self.stepper.step(robot, debug=False)
        return robot

    def run(self, robot, P, Rv, p_prev, r_prev):
        """Commands per model step; each is split into `substeps` linear increments.
        Returns final robot, positions (T,nv,3), strains, ok, max Newton iterations."""
        nsub = int(self.cfg["substeps"])
        nv = self.nv
        X = np.zeros((len(P), nv, 3))
        kap = np.zeros((len(P), nv - 2, 2))
        tau = np.zeros((len(P), nv - 2))
        bend = self.stepper.elastic_energies[BEND]
        twist = [e for e in self.stepper.elastic_energies.values() if isinstance(e, TwistEnergy)][0]
        for i in range(len(P)):
            for s in range(1, nsub + 1):
                a0, a = (s - 1) / nsub, s / nsub
                robot = self.advance(robot, (1 - a0) * p_prev + a0 * P[i], (1 - a0) * r_prev + a0 * Rv[i],
                                     (1 - a) * p_prev + a * P[i], (1 - a) * r_prev + a * Rv[i])
            p_prev, r_prev = P[i], Rv[i]
            X[i] = robot.state.q[:3 * nv].reshape(nv, 3)
            kap[i] = bend.get_strain(robot.state).reshape(nv - 2, 2)
            tau[i] = twist.get_strain(robot.state).reshape(-1)
        return robot, X, kap, tau

    def to_cable_twin(self, robot):
        nv, ne = self.nv, self.ne
        q = np.zeros(4 * nv - 1)
        x = robot.state.q[:3 * nv].reshape(nv, 3)
        for i in range(nv):
            q[4 * i:4 * i + 3] = x[i]
        q[3::4] = robot.state.q[3 * nv:3 * nv + ne]
        return q, robot.state.a1.copy(), robot.state.ref_twist.copy()


def main(fin, fout):
    t_start = time.time()
    d = np.load(fin, allow_pickle=True)
    cfg = d["cfg"].item()
    sc = Scene(cfg, d["a1_0"])
    nv = sc.nv

    # settle: move the gripper inward with heavy damping, then hold. Deterministic,
    # so the rest state is cached next to the output (keyed by scene and settling).
    h = hashlib.sha1(repr(sorted(cfg.items())).encode() + d["a1_0"].tobytes()
                     + d["settle_P"].tobytes()).hexdigest()[:16]
    fsettle = Path(fout).with_name(f"settle_{h}.npz")
    fields = ("q", "a1", "a2", "m1", "m2", "ref_twist")
    if fsettle.exists():
        st = np.load(fsettle)
        rest = sc.robot0.update(u=np.zeros_like(sc.robot0.state.u),
                                **{k: st[k] for k in fields})
    else:
        sc.set_damping(float(cfg["settle_damping"]))
        p_end = np.array([float(cfg["length"]), 0.0, 0.0])
        robot, _, _, _ = sc.run(sc.robot0, d["settle_P"], np.zeros_like(d["settle_P"]),
                                p_end, np.zeros(3))
        rest = robot.update(u=np.zeros_like(robot.state.u))
        np.savez(fsettle, **{k: getattr(rest.state, k) for k in fields})
    q_rest, a1_rest, rt_rest = sc.to_cable_twin(rest)

    sc.set_damping(float(cfg["damping"]))
    P, Rv = d["P"], d["Rv"]
    n, T = P.shape[:2]
    X = np.full((n, T, nv, 3), np.nan)
    kap = np.full((n, T, nv - 2, 2), np.nan)
    tau = np.full((n, T, nv - 2), np.nan)
    ok = np.zeros(n, bool)
    p0 = rest.state.q[3 * (nv - 1):3 * nv].copy()
    for j in range(n):
        try:
            _, X[j], kap[j], tau[j] = sc.run(rest, P[j], Rv[j], p0, np.zeros(3))
            ok[j] = True
        except ValueError as e:          # Newton iteration limit
            print(f"program {j}: {e}", flush=True)
    np.savez(fout, X=X, kappa=kap, tau=tau, ok=ok, q_rest=q_rest, a1_rest=a1_rest,
             ref_twist_rest=rt_rest, gravity_factor=sc.gravity_factor, n_split=sc.n_split,
             time=time.time() - t_start)
    print(f"dismech: {n} programs, {ok.sum()} ok, {sc.n_split} split steps, "
          f"gravity factor {sc.gravity_factor:.3f}, "
          f"{time.time() - t_start:.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
