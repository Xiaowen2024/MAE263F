"""Wall-clock cost of one 150-step rollout and of its gradient (after compilation),
and the largest Newton iteration count over the matched-reference programs."""

import json
import time

from common import *  # noqa: F401,F403
from common import RESULTS, TRACKED, np, jax, jnp, sc

from calibrate import programs, reference
from cable_twin import sim

cfg, rod, s_init, setup = reference("matched")
opt = sc.options(cfg)
progs = programs(s_init)
P, Rv = progs[0]


def loss(EI, P):
    _, qs = sim.rollout(s_init, rod._replace(EI=EI), P, Rv, setup, opt)
    return jnp.sum(sim.node_positions(qs, jnp.array(TRACKED)) ** 2)


roll = jax.jit(lambda P, Rv: sim.rollout_with_info(s_init, rod, P, Rv, setup, opt))
grad = jax.jit(jax.grad(loss, argnums=(0, 1)))
jax.block_until_ready(roll(P, Rv))
jax.block_until_ready(grad(rod.EI, P))


def best_of(f, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        jax.block_until_ready(f())
        ts.append(time.perf_counter() - t0)
    return min(ts)


out = dict(rollout_s=best_of(lambda: roll(P, Rv)), grad_s=best_of(lambda: grad(rod.EI, P)),
           max_newton_iter=int(max(int(np.max(roll(*p)[2][1])) for p in progs)),
           steps=int(P.shape[0]))
print(out)
json.dump(out, open(RESULTS / "timing.json", "w"), indent=1)
