"""Revision experiment E2r: inexact reference flows and misspecified derivatives (count simulator, M1).

The simulated population always deploys the converged equilibrium policy of the true model. The analyst builds
first-order martingale weights from an approximate reference in three ways:
  'stop'   : flow of the policy returned by a solver stopped after k iterations; true-model derivatives evaluated
             along that flow (reference-flow error only);
  'mis'    : flow of the equilibrium of a misspecified model (congestion slope or transmission rate scaled by v);
             true-model derivatives along that flow (reference-flow error only);
  'misd'   : same misspecified model, but its OWN event-probability/cost derivatives and policy kernels are used in
             the backward recursion (flow and derivative misspecification); centring always uses the true kernel;
  'scaled' : m_hat = m + s (m_stop1 - m) with s chosen so that max_t ||m_hat_t - m_t||_1 = c / sqrt(N)
             (N-dependent tolerance); true-model derivatives along m_hat.
For each reference the script records the flow error in the norm of Theorem 4, the event-probability error,
the weight error e_w^2 = sum_s (h_s - h~_s)' Sigma_s (h_s - h~_s) [+ input part], and the solver residual, and
then simulates all weight sets on common count-simulator paths.
usage: python -m mfcv.rev_eps <name> <base npz tag> <Ns comma> <R> <outdir>"""
import sys, os, json, copy
import numpy as np
from . import configs as CF, core as C, counts as CT, npzmodel as NM

STOP = {'braess': [1, 2, 3, 5, 8, 12, 20, 30], 'sir': [1, 2, 3, 5, 10, 20, 50, 100]}
MIS = {'braess': ('b', [0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.5]), 'sir': ('beta', [0.8, 0.9, 0.95, 1.05, 1.1, 1.2, 1.5])}
SCALE_C = [0.3, 1.0, 3.0]
SEED = {'braess': 31, 'sir': 32}


def build_mis(name, theta, v):
    if name == 'braess':
        return CF.build(name, theta, b=(45. * v, 0, 0, 45. * v, 0))
    return CF.build(name, theta, beta=0.5 * v)


def main():
    name, base, Ns, R, outdir = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]), sys.argv[5]
    theta = {'braess': 6.0, 'sir': 1.0}[name]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ms, d, mod, m, P, _ = NM.load(os.path.join(root, 'data', base + '.npz'), base)
    T, n, pd = ms.T, ms.n, max(ms.pdim, 1)
    lin = C.linearize(ms, m); adj = C.adjoint(ms, m, P, lin); S = C.innov_cov(ms, m, P)
    h, k = adj['h'], adj['k'].reshape(T, pd)
    s2 = sum(h[s] @ S[s] @ h[s] for s in range(T + 1))
    eb = lambda t: ms.eta_mean(min(t, T - 1))

    def werr(hh):
        dh = h - hh
        return float(sum(dh[s] @ S[s] @ dh[s] for s in range(T + 1)))

    def weights_true_at(mt):
        pt = np.array([ms.p(t, mt[t], eb(t)) for t in range(T)])
        lf = C.linearize(ms, mt); af = C.adjoint(ms, mt, pt, lf)
        return af['h'], af['k'].reshape(T, pd), pt

    recs, sets = [], []
    # exact reference first
    recs.append(dict(mode='exact', value=0.0, eps_flow_l1=0.0, eps_env=0.0, werr2=0.0, floor=0.0, resid=None))
    sets.append(CT.weight_set(d, h, k))
    for kk in STOP[name]:
        ma, solver = CF.build(name, theta); hist = CF.solve(ma, solver, iters=kk)
        mt, _ = C.forward(ma)
        hh, kw, pt = weights_true_at(mt)
        e = werr(hh)
        recs.append(dict(mode='stop', value=kk, eps_flow_l1=float(np.abs(mt - m).sum(1).max()), eps_flow_max=float(np.abs(mt - m).max()),
                         eps_env=float(np.abs(pt - P).max()), werr2=e, floor=e / s2, resid=float(hist[-1])))
        sets.append(CT.weight_set(d, hh, kw))
        if kk == 1:
            m_stop1 = mt.copy()
    pname, vals = MIS[name]
    for v in vals:
        ma, solver = build_mis(name, theta, v); CF.solve(ma, solver)
        mt, Pa = C.forward(ma)
        hh, kw, pt = weights_true_at(mt)
        e = werr(hh)
        recs.append(dict(mode='mis', value=v, eps_flow_l1=float(np.abs(mt - m).sum(1).max()), eps_flow_max=float(np.abs(mt - m).max()),
                         eps_env=float(np.abs(pt - P).max()), werr2=e, floor=e / s2, resid=None))
        sets.append(CT.weight_set(d, hh, kw))
        # derivative misspecification: surrogate's own derivatives and policy kernels in the backward pass
        la = C.linearize(ma, mt); aa = C.adjoint(ma, mt, Pa, la)
        e = werr(aa['h'])
        recs.append(dict(mode='misd', value=v, eps_flow_l1=float(np.abs(mt - m).sum(1).max()), eps_flow_max=float(np.abs(mt - m).max()),
                         eps_env=float(np.abs(Pa - P).max()), werr2=e, floor=e / s2, resid=None))
        sets.append(CT.weight_set(d, aa['h'], aa['k'].reshape(T, pd)))
    base_dir = m_stop1 - m
    l1 = np.abs(base_dir).sum(1).max()
    scaled_index = {}
    for N in Ns:
        for cc in SCALE_C:
            s = cc / np.sqrt(N) / l1
            mt = m + s * base_dir
            hh, kw, pt = weights_true_at(mt)
            e = werr(hh)
            scaled_index[(N, cc)] = len(sets)
            recs.append(dict(mode='scaled', value=cc, N=N, eps_flow_l1=float(cc / np.sqrt(N)), eps_env=float(np.abs(pt - P).max()),
                             werr2=e, floor=e / s2, resid=None))
            sets.append(CT.weight_set(d, hh, kw))
    os.makedirs(outdir, exist_ok=True)
    json.dump(dict(name=name, base=base, sigma2=float(s2), recs=recs), open(os.path.join(outdir, f'{name}_eps_refs.json'), 'w'), indent=1)
    for N in Ns:
        path = os.path.join(outdir, f'{name}_eps_N{N}.npz')
        if os.path.exists(path):
            continue
        Fs, MCs = [], []
        for c in range((R + 999) // 1000):
            F, MC, *_ = CT.run(d, mod, N, min(1000, R - 1000 * c), SEED[name] * 10_000_000 + (N % 9973) * 100 + c, sets)
            Fs.append(F); MCs.append(MC.sum(2))
        np.savez_compressed(path, F=np.concatenate(Fs), M=np.concatenate(MCs))
        print(name, N, 'done', flush=True)


if __name__ == '__main__':
    main()
