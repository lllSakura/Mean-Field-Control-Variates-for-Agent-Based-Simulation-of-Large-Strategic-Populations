
"""Prepare one testbed instance: solve the MFE, compute mean-field theory quantities, export simulator inputs.
usage: python mfcv/prep.py <name> <theta> <tag> [pair=1] [Ngrid comma list]"""
import sys, os, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import core as C, configs as CF, pool as PL

def theory(m, P, mref, model, pair, Ngrid, eps=None, lin=None):
    t0 = time.time()
    if lin is None: lin = C.linearize(model, mref)
    adj = C.adjoint(model, mref, P, lin)
    S = C.innov_cov(model, mref, P)
    T = model.T; pd = max(model.pdim, 1)
    Wn = np.array([model.cnaive(t, mref[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)])
    t_adj = time.time() - t0
    out = dict(t_adjoint=t_adj)
    J = sum(model.phi(t, mref[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)); out['J_MF'] = float(J)
    ctrls = [(adj['g'], adj['k']), (Wn, None)]
    # per-time naive controls and initial-condition controls (if random initial state)
    for t in range(T + 1):
        W = np.zeros_like(Wn); W[t] = Wn[t]; ctrls.append((W, None))
    Cv = C.asym_cov(model, mref, P, adj, S, ctrls)
    out['sigma2_F'] = float(Cv[0, 0]); out['var_LR'] = float(Cv[1, 1]); out['cov_LR'] = float(Cv[0, 1])
    out['rho2_naive'] = float(Cv[0, 2] ** 2 / (Cv[0, 0] * Cv[2, 2]))
    idx = [0] + list(range(3, 3 + T + 1))
    out['R2_timedisagg'] = C.r2_from_cov(Cv[np.ix_(idx, idx)])
    if pair:
        Cz = C.z_cov(model, mref, P, lin, S)
        pr = {}
        for N in Ngrid:
            V, dec = C.predict_shadow_residual(model, mref, P, lin, adj, Cz, N, eps=eps)
            pr[str(N)] = dict(VRF=float(V * N / Cv[0, 0]), dec_max=float(dec.max()), dec_mean=float(dec.mean()))
        out['pred_LR'] = pr
    out['t_theory'] = time.time() - t0
    return out, adj, Wn, lin

def main():
    name, theta, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    pair = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    Ngrid = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else [100, 316, 1000, 3162, 10000, 31623, 100000]
    model, solver = CF.build(name, theta)
    t0 = time.time(); hist = CF.solve(model, solver); t_solve = time.time() - t0
    mref, P = C.forward(model)
    out, adj, Wn, lin = theory(None, P, mref, model, pair, Ngrid)
    out.update(name=name, theta=theta, n=model.n, T=model.T, pdim=model.pdim, t_solve=t_solve, fp_iters=len(hist), fp_resid=float(hist[-1]))
    T = model.T; pd = max(model.pdim, 1)
    PL.export_inputs(model, os.path.join('data', tag + '.npz'), pref=P, mref=mref, adj=adj, Wlist=[adj['g'], Wn],
                     Weta=np.stack([adj['k'].reshape(T, pd), np.zeros((T, pd))]), cnaive=Wn)
    pickle.dump(dict(model=model, mref=mref, P=P, adj=adj, Wn=Wn, lin=lin), open(os.path.join('data', tag + '.pkl'), 'wb'))
    json.dump(out, open(os.path.join('data', tag + '_theory.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'pred_LR'}))

if __name__ == '__main__':
    main()
