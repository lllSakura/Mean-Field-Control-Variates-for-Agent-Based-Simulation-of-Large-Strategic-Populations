
"""Testbed configurations."""
import os, re, numpy as np
from . import network as NW, sir as SI, ride as RD, core as C

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def _sioux_data():
    txt = open(os.path.join(HERE, 'data', 'SiouxFalls_net.tntp')).read()
    links = []
    for l in txt.split('\n'):
        if not l.strip() or l.startswith('<') or l.startswith('~'): continue
        p = l.replace(';', '').split()
        if len(p) >= 10: links.append((int(p[0]), int(p[1]), float(p[2]), float(p[3]), float(p[4])))
    od = {}; cur = None
    for l in open(os.path.join(HERE, 'data', 'SiouxFalls_trips.tntp')).read().split('\n'):
        if l.startswith('Origin'): cur = int(l.split()[1])
        elif cur and ':' in l:
            for a, b in re.findall(r'(\d+)\s*:\s*([\d.]+)', l): od[(cur, int(a))] = float(b)
    return links, od

def siouxfalls(theta=0.0, dests=(10, 16, 20, 7), kbar=0.08, T=120, Tdep=30, temp=1.0, alpha=1.0, beta=1.0):
    links, od = _sioux_data()
    tail = [l[0] - 1 for l in links]; head = [l[1] - 1 for l in links]
    fft = np.array([l[4] for l in links]); cap = np.array([l[2] for l in links])
    kappa = kbar * cap / cap.max()
    sel = {(o - 1, d - 1): v for (o, d), v in od.items() if d in dests and o != d and v > 0}
    tot = sum(sel.values()); sel = {k: v / tot for k, v in sel.items()}
    toll = np.zeros(len(links))
    if theta:  # cordon toll on links entering node 10 (index 9)
        toll[np.array(head) == 9] = theta
    return NW.Network(tail, head, fft, kappa, np.zeros(len(links)), [d - 1 for d in dests], sel, T, Tdep, P=60.0, alpha=alpha, beta=beta,
                      temp=temp, toll=toll)

SIRPAR = dict(L=(0.4, 0.8), h=(2.0, 20.0))
RIDEPAR = dict(peak=0.06, vlost=3.0)

def build(name, theta=0.0, **kw):
    if name == 'braess':
        m = NW.braess(toll=theta, **kw); solver = ('fp', {})
    elif name == 'siouxbpr':
        m = siouxfalls(theta=theta, kbar=0.08, alpha=0.15, beta=4.0, **kw); solver = ('pd', dict(iters=2000, a0=0.2))
    elif name == 'sioux':
        m = siouxfalls(theta=theta, **kw); solver = ('pd', dict(iters=2000, a0=0.2))
    elif name == 'sir':
        m = SI.SIR(theta=theta, **{**SIRPAR, **kw}); solver = ('pd', dict(iters=600, a0=0.5, tol=1e-10))
    elif name == 'ride':
        m = RD.Ride(theta=theta, **{**RIDEPAR, **kw}); solver = ('pd', dict(iters=800, a0=0.5, tol=1e-10))
    else: raise ValueError(name)
    return m, solver

MODULE = {'braess': 'mfcv.network', 'sioux': 'mfcv.network', 'siouxbpr': 'mfcv.network', 'sir': 'mfcv.sir', 'ride': 'mfcv.ride'}

def solve(m, solver, iters=None):
    kind, opts = solver
    if kind == 'fp':
        if iters is not None: return m.solve_mfe(iters=iters)
        return m.solve_mfe()
    o = dict(opts)
    if iters is not None: o['iters'] = iters; o['tol'] = None
    return C.solve_policy_damped(m, **o)
