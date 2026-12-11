"""Revision experiment E1c: scaling of count-based controls with stored per-replication outputs.

For one testbed tag, builds the weight sets
  0 'MFM1'     : linear response h and input weights k (the first-order mean-field martingale control)
  1 'frozen'   : frozen-environment private cost-to-go r_t = c_t + K_t r_{t+1} (no externality), no input weights
  2 'frozen_k' : r with the correct input weights k
  3 'input'    : input term only (h = 0, k)
  4..          : h recomputed with other finite-difference steps (implementation-error check)
computes the theoretical limiting VRF of each set, the Hessians and bias constant b (models without exogenous
inputs and n <= 20), and simulates R replications at each N with the exact count simulator.
Outputs: results/rev/e1c/<tag>_theory.npz, results/rev/e1c/<tag>_N<N>.npz (F, MC, Q, seed list).
usage: python -m mfcv.rev_e1 <tag> <Ns comma> <R> <chunk> <outdir>"""
import sys, os, json, time
import numpy as np
from . import counts as CT, npzmodel as NM, core as C, analysis as AN

FD_STEPS = [1e-3, 1e-4, 1e-5, 1e-7, 1e-8]
TAG_SEED = {'braess_t6': 11, 'sioux_t0': 12, 'ride_t0': 13, 'sir_t1': 14, 'siouxbpr_t0': 15, 'siouxtop_t0': 16}


def frozen_weights(model, d, P):
    T = model.T
    c = np.asarray(d['cnaive'], float)
    r = np.zeros((T + 1, model.n)); r[T] = c[T]
    for t in range(T - 1, -1, -1):
        r[t] = c[t] + model.kernel(t, P[t]) @ r[t + 1]
    return r


def theory(tag, root, outdir):
    model, d, mod, m, P, err = NM.load(os.path.join(root, 'data', tag + '.npz'), tag)
    T, n, pd = model.T, model.n, max(model.pdim, 1)
    t0 = time.time(); lin = C.linearize(model, m); adj = C.adjoint(model, m, P, lin); t_lin = time.time() - t0
    S = C.innov_cov(model, m, P)
    Seta = [model.eta_cov(t) for t in range(T)] if model.pdim > 0 else None
    h, k = adj['h'], adj['k'].reshape(T, pd)
    def quad(dh, dk):
        v = sum(dh[s] @ S[s] @ dh[s] for s in range(T + 1))
        if model.pdim > 0:
            v += sum(dk[t] @ Seta[t] @ dk[t] for t in range(T))
        return float(v)
    s2 = quad(h, k)
    r = frozen_weights(model, d, P)
    zero_k = np.zeros((T, pd))
    sets = [('MFM1', h, k), ('frozen', r, zero_k), ('frozen_k', r, k), ('input', np.zeros_like(h), k)]
    fdinfo = {}
    for fd in FD_STEPS:
        lf = C.linearize(model, m, fd=fd); af = C.adjoint(model, m, P, lf)
        sets.append((f'fd{fd:g}', af['h'], af['k'].reshape(T, pd)))
    # Richardson-extrapolated reference for the derivative error
    l1 = C.linearize(model, m, fd=1e-4); l2 = C.linearize(model, m, fd=5e-5)
    a1 = C.adjoint(model, m, P, l1); a2 = C.adjoint(model, m, P, l2)
    href = (4 * a2['h'] - a1['h']) / 3; kref = (4 * a2['k'] - a1['k']).reshape(T, pd) / 3
    for name, hh, kk in sets:
        fdinfo[name] = dict(limVRF=quad(h - hh, k - kk) / s2, err_h_vs_ref=float(np.abs(hh - href).max()),
                            err_k_vs_ref=float(np.abs(kk - kref).max()) if model.pdim > 0 else 0.0,
                            floor_vs_ref=quad(href - hh, kref - kk) / s2)
    H = None; b = None; t_hess = None
    if model.pdim == 0 and n <= 20:
        t0 = time.time(); H = AN.hessians(model, m, P, lin, adj); t_hess = time.time() - t0
        b = 0.5 * sum(np.trace(H[s] @ S[s]) for s in range(T + 1))
    J = float(sum(model.phi(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)))
    info = dict(tag=tag, n=n, T=T, pdim=model.pdim, J=J, sigma2=s2, b=b, flow_err=err, t_linearize_adjoint=t_lin,
                t_hessian=t_hess, sets=[s[0] for s in sets], set_info=fdinfo)
    os.makedirs(outdir, exist_ok=True)
    np.savez_compressed(os.path.join(outdir, f'{tag}_theory.npz'), H=H if H is not None else np.zeros(1),
                        Wh=np.stack([s[1] for s in sets]), Wk=np.stack([s[2] for s in sets]), m=m, P=P)
    json.dump(info, open(os.path.join(outdir, f'{tag}_theory.json'), 'w'), indent=1)
    return model, d, mod, sets, H, info


def main():
    tag, Ns, R, chunk, outdir = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model, d, mod, sets, H, info = theory(tag, root, outdir)
    ws = [CT.weight_set(d, hh, kk) for (_, hh, kk) in sets]
    print(json.dumps({k: v for k, v in info.items() if k != 'set_info'}), flush=True)
    for N in Ns:
        path = os.path.join(outdir, f'{tag}_N{N}.npz')
        if os.path.exists(path):
            continue
        Fs, MCs, Qs, seeds, walls = [], [], [], [], []
        for c in range((R + chunk - 1) // chunk):
            seed = TAG_SEED[tag] * 10_000_000 + (N % 9_973) * 1000 + c
            t0 = time.perf_counter()
            F, MC, Q, _, _, _ = CT.run(d, mod, N, chunk, seed, ws, H=H)
            walls.append((time.perf_counter() - t0) / chunk)
            Fs.append(F); MCs.append(MC); Qs.append(Q); seeds.append(seed)
        np.savez_compressed(path, F=np.concatenate(Fs), MC=np.concatenate(MCs), Q=np.concatenate(Qs),
                            seeds=np.array(seeds), chunk=chunk, wall=np.array(walls))
        F = np.concatenate(Fs); M = np.concatenate(MCs)[:, 0, :].sum(1)
        print(tag, N, 'VRF M1 %.3e' % (np.var(F - M) / np.var(F)), 'ms/rep %.3f' % (1e3 * np.mean(walls)), flush=True)


if __name__ == '__main__':
    main()
