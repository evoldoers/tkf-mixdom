"""fb.run must agree exactly with the reference vgm.forward_backward."""
import time
import numpy as np
from vgm import forward_backward
from common import random_model, rand_seq
import fb
r = np.random.default_rng(5)
for (n, m) in [(0, 0), (4, 3), (7, 7), (9, 5)]:
    x, y = rand_seq(r, n), rand_seq(r, m)
    mdl = random_model(t=0.4, seed=2)
    a = forward_backward(mdl, x, y)
    b = fb.run(mdl, x, y)
    dz = abs(a['Z'] - b['Z']) / max(a['Z'], 1e-300)
    keys = set(a['counts']) | set(b['counts'])
    dc = max(abs(a['counts'].get(k, 0) - b['counts'].get(k, 0)) for k in keys) if keys else 0
    dp = np.max(np.abs(a['post'] - b['post']))
    print(f"  |x|={n} |y|={m}: dZ={dz:.2e} dcounts={dc:.2e} dpost={dp:.2e}")
    assert dz < 1e-12 and dc < 1e-10 and dp < 1e-10
x, y = rand_seq(r, 60), rand_seq(r, 60)
mdl = random_model(t=0.4, seed=2)
t0 = time.time(); fb.run(mdl, x, y); print(f"  60x60 FB with counts: {time.time()-t0:.3f} s")
print("OK")
