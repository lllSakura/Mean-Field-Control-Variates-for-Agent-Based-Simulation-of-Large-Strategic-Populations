"""Revision experiment E3r: design selection with an independent high-precision reference.

Stages (each idempotent; outputs under <outdir>):
  prep  <name> <thetas>      solve the MFE per design, linearise, adjoint, Hessian, b; export simulator inputs;
                             record offline times and fixed-point residuals
  ref   <name> <thetas> <Ns> reference means: a pilot run fixes the coefficients of a two-control estimator
                             (M1, M2 component) per design and N; an independent run of R_ref replications then
                             gives the reference mean and its standard error (unbiased: coefficients are fixed)
  pool  <name> <thetas> <Ns> independent evaluation pool: R_pool replications per design with plain F, M1, M2
  crn   <name> <thetas> <Ns> agent-level runs with common random numbers across designs (same seed per block),
                             plain F and M1, for the CRN comparisons
"""
import sys, os, json, time
import numpy as np
from . import configs as CF, core as C, analysis as AN, pool as PL, counts as CT, engine as E, npzmodel as NM

PREFIX = {'braess': 'bdes', 'sir': 'sdes'}
MODS = {'braess': 'mfcv.network', 'sir': 'mfcv.sir'}
SEEDBASE = {'braess': 21, 'sir': 22}


def tagof(name, th):
    return f'{PREFIX[name]}_{th:g}'


def prep(name, thetas, outdir):
    os.makedirs(outdir, exist_ok=True)
    recs = []
    for th in thetas:
        t0 = time.perf_counter()
        model, solver = CF.build(name, th); hist = CF.solve(model, solver)
        t_solve = time.perf_counter() - t0
        m, P = C.forward(model); T = model.T; pd = max(model.pdim, 1)
        t0 = time.perf_counter(); lin = C.linearize(model, m); adj = C.adjoint(model, m, P, lin); t_adj = time.perf_counter() - t0
        S = C.innov_cov(model, m, P)
        t0 = time.perf_counter(); H = AN.hessians(model, m, P, lin, adj); t_hess = time.perf_counter() - t0
        b = 0.5 * sum(np.trace(H[s] @ S[s]) for s in range(T + 1))
        s2 = sum(adj['h'][s] @ S[s] @ adj['h'][s] for s in range(T + 1))
        J = sum(model.phi(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1))
        Wn = np.array([model.cnaive(t, m[t], model.eta_mean(min(t, T - 1))) for t in range(T + 1)])
        tag = tagof(name, th)
        PL.export_inputs(model, os.path.join(outdir, tag + '.npz'), pref=P, mref=m, adj=adj, Wlist=[adj['g'], Wn],
                         Weta=np.stack([adj['k'].reshape(T, pd), np.zeros((T, pd))]), cnaive=Wn)
        np.save(os.path.join(outdir, tag + '_H.npy'), H)
        rec = dict(theta=th, tag=tag, J_MF=float(J), b=float(b), sigma2_F=float(s2), fp_resid=float(hist[-1]),
                   fp_iters=len(hist), t_solve=t_solve, t_adjoint=t_adj, t_hessian=t_hess)
        recs.append(rec); print(json.dumps(rec), flush=True)
    json.dump(recs, open(os.path.join(outdir, f'{PREFIX[name]}_prep.json'), 'w'), indent=1)


def _load(name, th, outdir):
    import importlib
    tag = tagof(name, th)
    d = dict(np.load(os.path.join(outdir, tag + '.npz')))
    H = np.load(os.path.join(outdir, tag + '_H.npy'))
    mod = importlib.import_module(MODS[name])
    return d, H, mod


def _seed(name, stage, j, N, c):
    return SEEDBASE[name] * 100_000_000 + stage * 10_000_000 + j * 100_000 + (N % 997) * 100 + c


def ref(name, thetas, Ns, outdir, R_pilot, R_ref, chunk):
    for N in Ns:
        path = os.path.join(outdir, f'{PREFIX[name]}_ref_N{N}.json')
        if os.path.exists(path):
            continue
        out = []
        for j, th in enumerate(thetas):
            d, H, mod = _load(name, th, outdir)
            ws = [CT.weight_set(d, d['hM'], d['kM'])]
            F, MC, Q, *_ = CT.run(d, mod, N, R_pilot, _seed(name, 1, j, N, 0), ws, H=H)
            X = np.c_[MC[:, 0, :].sum(1), Q]
            Xc = X - X.mean(0); beta = np.linalg.lstsq(Xc, F - F.mean(), rcond=None)[0]
            sums = np.zeros(3); sq = np.zeros(3); n_ = 0
            for c in range((R_ref + chunk - 1) // chunk):
                F, MC, Q, *_ = CT.run(d, mod, N, chunk, _seed(name, 2, j, N, c), ws, H=H)
                M1 = MC[:, 0, :].sum(1)
                Z = np.c_[F, F - M1 - Q, F - np.c_[M1, Q] @ beta]
                sums += Z.sum(0); sq += (Z ** 2).sum(0); n_ += len(F)
            mean = sums / n_; var = sq / n_ - mean ** 2
            out.append(dict(theta=th, R=n_, beta=beta.tolist(), mean=mean.tolist(), var=var.tolist(),
                            se=np.sqrt(var / n_).tolist(), estimators=['plain', 'M2_unit', 'M1M2_pilot']))
            print(N, th, 'ref %.5f se %.5f (plain se %.5f)' % (mean[2], np.sqrt(var[2] / n_), np.sqrt(var[0] / n_)), flush=True)
        json.dump(out, open(path, 'w'), indent=1)


def pool(name, thetas, Ns, outdir, R_pool, chunk):
    for N in Ns:
        path = os.path.join(outdir, f'{PREFIX[name]}_pool_N{N}.npz')
        if os.path.exists(path):
            continue
        Fs, M1s, Qs = [], [], []
        for j, th in enumerate(thetas):
            d, H, mod = _load(name, th, outdir)
            ws = [CT.weight_set(d, d['hM'], d['kM'])]
            f, m1, q = [], [], []
            for c in range((R_pool + chunk - 1) // chunk):
                F, MC, Q, *_ = CT.run(d, mod, N, chunk, _seed(name, 3, j, N, c), ws, H=H)
                f.append(F); m1.append(MC[:, 0, :].sum(1)); q.append(Q)
            Fs.append(np.concatenate(f)); M1s.append(np.concatenate(m1)); Qs.append(np.concatenate(q))
        np.savez_compressed(path, F=np.array(Fs), M1=np.array(M1s), Q=np.array(Qs), thetas=np.array(thetas))
        print('pool', N, 'done', flush=True)


def crn(name, thetas, Ns, outdir, R, chunk):
    for N in Ns:
        path = os.path.join(outdir, f'{PREFIX[name]}_crn_N{N}.npz')
        if os.path.exists(path):
            continue
        Fs, Ms = [], []
        for j, th in enumerate(thetas):
            d, H, mod = _load(name, th, outdir)
            T, n, pdim = int(d['T']), int(d['n']), int(d['pdim'])
            args = [d[k] for k in ['m0cum', 'Aptr', 'Aidx', 'Acum', 'Bptr', 'Bidx', 'Bcum']]
            f, mm = [], []
            for c in range((R + chunk - 1) // chunk):
                seed = SEEDBASE[name] * 100_000_000 + 4 * 10_000_000 + (N % 997) * 100 + c   # same for all designs
                F, M = E.simulate_mfm(N, chunk, seed, T, n, pdim, *args, d['hM'], d['AhM'], d['BhM'], d['kM'], d['etabar'],
                                      d['m0'], mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'])
                f.append(F); mm.append(M)
            Fs.append(np.concatenate(f)); Ms.append(np.concatenate(mm))
        np.savez_compressed(path, F=np.array(Fs), M1=np.array(Ms), thetas=np.array(thetas))
        print('crn', N, 'done', flush=True)


def main():
    stage, name = sys.argv[1], sys.argv[2]
    thetas = [float(x) for x in sys.argv[3].split(',')]
    outdir = sys.argv[-1]
    if stage == 'prep':
        prep(name, thetas, outdir)
    else:
        Ns = [int(x) for x in sys.argv[4].split(',')]
        if stage == 'ref':
            ref(name, thetas, Ns, outdir, int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]))
        elif stage == 'pool':
            pool(name, thetas, Ns, outdir, int(sys.argv[5]), int(sys.argv[6]))
        elif stage == 'crn':
            crn(name, thetas, Ns, outdir, int(sys.argv[5]), int(sys.argv[6]))


if __name__ == '__main__':
    main()
