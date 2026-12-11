
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import core as C, configs as CF
name = sys.argv[1]; thetas = [float(x) for x in sys.argv[2].split(',')]; out = sys.argv[3]
kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
res = []
for th in thetas:
    m, solver = CF.build(name, th, **kw); t0 = time.time(); h = CF.solve(m, solver)
    mm, P = C.forward(m); T = m.T
    J = sum(m.phi(t, mm[t], m.eta_mean(min(t, T - 1))) for t in range(T + 1))
    res.append(dict(theta=th, J=float(J), resid=float(h[-1]), iters=len(h), time=time.time() - t0,
                    final=[float(x) for x in mm[-1]], kw=kw))
    json.dump(res, open(out, 'w'))
