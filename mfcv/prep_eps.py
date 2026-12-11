"""E2: approximate reference flows. The ABM agents play the converged equilibrium policy; the analyst uses an
approximate mean-field flow m_tilde (early-stopped fixed-point solver, or the equilibrium of a misspecified model)
to build the shadow environment, the linearisation and the adjoint weights.
usage: python mfcv/prep_eps.py <name> <theta> <base_tag> <mode stop|mis> <values comma> <param name for mis>"""
import sys, os, json, pickle, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import core as C, configs as CF, pool as PL

def main():
    name, theta, base, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    vals = [float(x) for x in sys.argv[5].split(',')]
    pname = sys.argv[6] if len(sys.argv) > 6 else None
    pk = pickle.load(open(f'data/{base}.pkl', 'rb'))
    ms, mstar, Pstar, adjs, lins = pk['model'], pk['mref'], pk['P'], pk['adj'], pk['lin']
    T = ms.T; pd = max(ms.pdim, 1); eb = lambda t: ms.eta_mean(min(t, T - 1))
    th = json.load(open(f'data/{base}_theory.json')); s2 = th['sigma2_F']
    S = C.innov_cov(ms, mstar, Pstar); Cz = C.z_cov(ms, mstar, Pstar, lins, S)
    out = []
    for v in vals:
        if mode == 'stop':
            ma, solver = CF.build(name, theta); CF.solve(ma, solver, iters=int(v))
        else:
            kw = {}
            if name == 'braess' and pname == 'b':
                kw = dict(b=(45. * v, 0, 0, 45. * v, 0))
            elif name == 'sir' and pname == 'beta':
                kw = dict(beta=0.5 * v)
            ma, solver = CF.build(name, theta, **kw); CF.solve(ma, solver)
        mt, _ = C.forward(ma)                       # analyst's approximate flow
        pt = np.array([ms.p(t, mt[t], eb(t)) for t in range(T)])   # agent code evaluated at the approximate flow
        mref, _ = C.forward(ms, pref=pt)           # exact law of the shadow agents
        lin = C.linearize(ms, mt); adj = C.adjoint(ms, mt, pt, lin)
        Wn = np.array([ms.cnaive(t, mt[t], eb(t)) for t in range(T + 1)])
        tag = f'{base}_{mode}{v:g}'
        PL.export_inputs(ms, os.path.join('data', tag + '.npz'), pref=pt, mref=mref, adj=adj, Wlist=[adj['g'], Wn],
                         Weta=np.stack([adj['k'].reshape(T, pd), np.zeros((T, pd))]), cnaive=Wn)
        eps_env = Pstar - pt
        dh = adjs['h'] - adj['h']; dk = adjs['k'].reshape(T, pd) - adj['k'].reshape(T, pd)
        floor_mfm = sum(dh[s] @ S[s] @ dh[s] for s in range(T + 1))
        if ms.pdim > 0: floor_mfm += sum(dk[t] @ ms.eta_cov(t) @ dk[t] for t in range(T))
        pred = {}
        for N in [1000, 10000]:
            V, dec = C.predict_shadow_residual(ms, mstar, Pstar, lins, adjs, Cz, N, eps=eps_env)
            pred[str(N)] = float(V * N / s2)
        rec = dict(tag=tag, mode=mode, value=v, eps_flow=float(np.abs(mt - mstar).max()), eps_env=float(np.abs(eps_env).max()),
                   eps_env_l1=float(np.sum(mstar[:T] * np.abs(eps_env)) / T), floor_MFM1=float(floor_mfm / s2), pred_LR=pred,
                   JMF_approx=float(sum(ms.phi(t, mt[t], eb(t)) for t in range(T + 1))))
        out.append(rec); print(json.dumps(rec), flush=True)
        json.dump(out, open(f'data/{base}_eps_{mode}.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
