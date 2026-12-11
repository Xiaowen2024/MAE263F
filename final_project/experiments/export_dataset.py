"""Export the reference dataset of one condition: `python export_dataset.py <cond> ...`.

results/dataset/<cond>.npz (compressed) holds everything needed to refit and
re-plan without re-running the reference simulator:
  cfg_json        scene and discretization (CableConfig) and true parameters
  q_rest, a1_rest, ref_twist_rest   observed initial state (cable_twin layout)
  P, Rv           (n, T, 3) gripper position / rotation-vector commands per step
  X               (n, T, nv, 3) reference node positions after each step
  split           (n,) "train" | "test" | "task" | "task_ood"
  program_id      (n,) the ids used in calibrate.py / plan.py
Rows 0-5 train both models, 6-9 are held out (tasks 6-9 of the benchmark),
then the 8 extra benchmark targets and the 6 larger-roll targets.
"""

import json
import sys
from dataclasses import asdict

from common import *  # noqa: F401,F403
from common import RESULTS, np

from calibrate import N_TRAIN, CONDITIONS, programs, reference, trajectories
from plan import tasks


def main(cond):
    ref = reference(cond)
    cfg, rod, s_init, _ = ref
    progs = programs(s_init)
    ids = list(range(len(progs)))
    split = ["train"] * N_TRAIN + ["test"] * (len(progs) - N_TRAIN)
    for ood in (False, True):
        for i, P, Rv in tasks(s_init, ood):
            if i < len(progs):          # tasks 6-9 are the held-out programs
                continue
            progs.append((P, Rv))
            ids.append(i)
            split.append("task_ood" if ood else "task")
    X = trajectories(cond, progs, ref=ref)
    info = dict(cond=cond, reference=CONDITIONS[cond], cfg=asdict(cfg),
                EI=float(rod.EI), GJ=float(rod.GJ), EA=float(rod.EA),
                damping=float(rod.damping), EI_nl=float(rod.EI_nl))
    out = RESULTS / "dataset"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{cond}.npz", cfg_json=json.dumps(info),
                        q_rest=np.asarray(s_init.q), a1_rest=np.asarray(s_init.a1),
                        ref_twist_rest=np.asarray(s_init.ref_twist),
                        P=np.stack([np.asarray(p[0]) for p in progs]),
                        Rv=np.stack([np.asarray(p[1]) for p in progs]),
                        X=np.stack(X), split=np.array(split), program_id=np.array(ids))
    print(cond, len(progs), "programs ->", out / f"{cond}.npz")


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
