"""Run the DisMech reference (dismech_ref.py, separate Python 3.13 env) from the JAX side.

`simulate(cfg, P, Rv)` writes the scene and the gripper commands to an .npz,
runs dismech_ref.py in the DisMech environment, and returns its output. Results
are cached in results/dismech/ by a hash of the input, so repeated calls with
the same programs (e.g. the training data used by calibrate.py and hybrid.py)
run DisMech once.
"""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np

from common import RESULTS, sc

DISMECH_PY = Path(os.environ.get("DISMECH_PY", Path.home() / ".conda-envs/dismech/bin/python"))
SCRIPT = Path(__file__).with_name("dismech_ref.py")
CACHE = RESULTS / "dismech"


def settle_commands(cfg: sc.CableConfig):
    """Gripper positions of the settling phase, as in scenario.settle."""
    p0 = np.array([cfg.length, 0.0, 0.0])
    p1 = np.array([cfg.start_span * cfg.length, 0.0, 0.0])
    n_move = int(round(cfg.settle_move / cfg.dt))
    n_hold = int(round(cfg.settle_hold / cfg.dt))
    a = sc.smoothstep(np.arange(1, n_move + 1) / n_move)
    return np.concatenate([p0 + a[:, None] * (p1 - p0), np.repeat(p1[None], n_hold, 0)])


def simulate(cfg: sc.CableConfig, P, Rv, substeps=1, tol=1e-10):
    """DisMech trajectories for commands P, Rv of shape (n, T, 3) (or (T, 3))."""
    P, Rv = np.asarray(P, float), np.asarray(Rv, float)
    single = P.ndim == 2
    if single:
        P, Rv = P[None], Rv[None]
    _, s0 = sc.make(cfg)
    c = asdict(cfg)
    c.update(substeps=int(substeps), tol=float(tol))
    buf = io.BytesIO()
    np.savez(buf, cfg=np.array(c, dtype=object), a1_0=np.asarray(s0.a1),
             settle_P=settle_commands(cfg), P=P, Rv=Rv)
    key = hashlib.sha1(buf.getvalue()).hexdigest()[:16]
    CACHE.mkdir(exist_ok=True)
    fin, fout = CACHE / f"{key}_in.npz", CACHE / f"{key}.npz"
    if not fout.exists():
        fin.write_bytes(buf.getvalue())
        env = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", MPLBACKEND="Agg")
        r = subprocess.run([str(DISMECH_PY), "-I", str(SCRIPT), str(fin), str(fout)],
                           capture_output=True, text=True, env=env)
        if r.returncode != 0:
            raise RuntimeError(f"DisMech failed:\n{r.stdout}\n{r.stderr}")
        print(r.stdout.strip().splitlines()[-1], flush=True)
    out = dict(np.load(fout))
    if single:
        for k in ("X", "kappa", "tau", "ok"):
            out[k] = out[k][0]
    return out
