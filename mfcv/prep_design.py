"""E3 preparation: for each design value theta, solve the MFE, compute J_MF, the second-order bias constant
b = 0.5 * sum_s tr(H_s Sigma_s) (so that E F_N ~ J_MF + b/N), and export simulator inputs.
usage: python mfcv/prep_design.py <name> <thetas comma> <prefix>"""
import sys, os, json, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import core as C, configs as CF, pool as PL, analysis as AN

def main():
    name = sys.argv[1]; thetas = [float(x) for x in sys.argv[2].split(',')]; prefix = sys.argv[3]
    out = []
    for th in thetas:
        t0 = time.time()
        model, solver = CF.build(name, th); hist = CF.solve(model, solver)
        m, P = C.forward(model); T = model.T; pd = max(model.pdim, 1)
        lin = C.linearize(model, m); adj = C.adjoint(model, m, P, lin); S = C.innov_cov(model, m, P)
        Wn = np.array([model.cnaive(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)])
        J = sum(model.phi(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1))
        s2 = sum(adj['h'][s] @ S[s] @ adj['h'][s] for s in range(T + 1))
        b = None
        if model.pdim == 0 and model.n <= 20:
            H = AN.hessians(model, m, P, lin, adj)
            b = 0.5 * sum(np.trace(H[s] @ S[s]) for s in range(T + 1))
            pickle.dump(dict(model=model, mref=m, P=P, adj=adj, lin=lin, H=H), open(f'data/{prefix}_{th:g}.pkl', 'wb'))
        tag = f'{prefix}_{th:g}'
        PL.export_inputs(model, os.path.join('data', tag + '.npz'), pref=P, mref=m, adj=adj, Wlist=[adj['g'], Wn],
                         Weta=np.stack([adj['k'].reshape(T, pd), np.zeros((T, pd))]), cnaive=Wn)
        rec = dict(theta=th, tag=tag, J_MF=float(J), b=None if b is None else float(b), sigma2_F=float(s2), fp_resid=float(hist[-1]),
                   time=time.time() - t0)
        out.append(rec); print(json.dumps(rec), flush=True)
        json.dump(out, open(f'data/{prefix}_design_{thetas[0]:g}_{thetas[-1]:g}.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
