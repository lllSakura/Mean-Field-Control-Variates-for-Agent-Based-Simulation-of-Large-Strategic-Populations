"""Analysis of the revision experiments: VRFs with paired bootstrap intervals, independent-pilot fitted
coefficients with refitting bootstrap, optimal-coefficient estimates, log-log slopes with bootstrap intervals and
cut-off sensitivity, zero-mean diagnostics and finite-population discrepancy J_N - J."""
import os, json
import numpy as np

SETS = ['MFM1', 'frozen', 'frozen_k', 'input', 'fd0.001', 'fd0.0001', 'fd1e-05', 'fd1e-07', 'fd1e-08']


def load_e1c(outdir, tag, N):
    z = np.load(os.path.join(outdir, f'{tag}_N{N}.npz'))
    F, MC, Q = z['F'], z['MC'], z['Q']
    C = {s: MC[:, i, :].sum(1) for i, s in enumerate(SETS)}
    C['M1_init'] = MC[:, 0, 0]; C['M1_input'] = MC[:, 0, 1]; C['M1_trans'] = MC[:, 0, 2]
    if np.any(Q != 0):
        C['M2'] = C['MFM1'] + Q; C['Q'] = Q
    return F, C, z


def vrf_ci(F, C, B=2000, seed=0):
    rng = np.random.default_rng(seed); R = len(F)
    v = np.var(F - C, ddof=1) / np.var(F, ddof=1)
    bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, R, R); bs[b] = np.var(F[i] - C[i], ddof=1) / np.var(F[i], ddof=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(v), float(lo), float(hi)


def beta_star(F, C, B=1000, seed=1):
    rng = np.random.default_rng(seed); R = len(F)
    b0 = np.cov(F, C)[0, 1] / np.var(C, ddof=1)
    bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, R, R); bs[b] = np.cov(F[i], C[i])[0, 1] / np.var(C[i], ddof=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(b0), float(lo), float(hi)


def pilot_fit(F, X, Rp, B=1000, seed=2):
    """Coefficient(s) fitted on the first Rp replications (an independent pilot: separate seed chunk), frozen and
    applied to the remaining replications. Returns VRF on the evaluation set and a bootstrap interval that refits
    the coefficient in every resample (pilot and evaluation sets resampled independently)."""
    X = np.asarray(X).reshape(len(F), -1)
    Fp, Xp, Fe, Xe = F[:Rp], X[:Rp], F[Rp:], X[Rp:]
    def fit(Fp, Xp):
        Xc = Xp - Xp.mean(0); return np.linalg.lstsq(Xc, Fp - Fp.mean(), rcond=None)[0]
    beta = fit(Fp, Xp)
    v = np.var(Fe - Xe @ beta, ddof=1) / np.var(Fe, ddof=1)
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for b in range(B):
        ip = rng.integers(0, Rp, Rp); ie = rng.integers(0, len(Fe), len(Fe))
        bb = fit(Fp[ip], Xp[ip]); bs[b] = np.var(Fe[ie] - Xe[ie] @ bb, ddof=1) / np.var(Fe[ie], ddof=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(v), float(lo), float(hi), beta.tolist()


def slope_ci(Ns, data, cname, Nmin, B=1000, seed=3):
    """data[N] = (F, C dict). Slope of log VRF on log N over N >= Nmin, with a bootstrap that resamples
    replications independently within each N."""
    Ns = [N for N in Ns if N >= Nmin and cname in data[N][1]]
    if len(Ns) < 3:
        return None
    x = np.log(np.array(Ns, float))
    def vr(F, C):
        return np.var(F - C, ddof=1) / np.var(F, ddof=1)
    y = np.log([vr(data[N][0], data[N][1][cname]) for N in Ns])
    s0 = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for b in range(B):
        yy = []
        for N in Ns:
            F, C = data[N][0], data[N][1][cname]; i = rng.integers(0, len(F), len(F)); yy.append(np.log(vr(F[i], C[i])))
        bs[b] = np.polyfit(x, yy, 1)[0]
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(slope=float(s0), lo=float(lo), hi=float(hi), Ns=Ns)


def tstat(x):
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def summarise_e1c(outdir, tag, Ns, Rp=1000):
    th = json.load(open(os.path.join(outdir, f'{tag}_theory.json')))
    data = {}; res = dict(tag=tag, theory=th, N={})
    for N in Ns:
        p = os.path.join(outdir, f'{tag}_N{N}.npz')
        if not os.path.exists(p):
            continue
        F, C, z = load_e1c(outdir, tag, N)
        data[N] = (F, C)
        r = dict(R=len(F), meanF=float(F.mean()), seF=float(F.std(ddof=1) / np.sqrt(len(F))), NvarF=float(N * F.var(ddof=1)),
                 ms_per_rep=float(1e3 * z['wall'].mean()), seeds=z['seeds'].tolist())
        r['VRF'] = {c: vrf_ci(F, C[c]) for c in ['MFM1', 'frozen', 'frozen_k', 'input', 'M2'] + SETS[4:] if c in C}
        r['VRF_pilot'] = {c: pilot_fit(F, C[c], Rp) for c in ['MFM1', 'frozen_k', 'M2'] if c in C}
        if 'M2' in C:
            r['VRF_pilot']['M1+Q'] = pilot_fit(F, np.c_[C['MFM1'], C['Q']], Rp)
        r['beta_star'] = {c: beta_star(F, C[c]) for c in ['MFM1', 'M2'] if c in C}
        r['t_mean'] = {c: tstat(C[c]) for c in ['MFM1', 'M1_init', 'M1_input', 'M1_trans', 'Q', 'frozen_k'] if c in C and np.any(C[c] != 0)}
        best = 'M2' if 'M2' in C else 'MFM1'
        Z = F - C[best]
        r['JN_minus_J'] = dict(est=float(Z.mean() - th['J']), se=float(Z.std(ddof=1) / np.sqrt(len(Z))), estimator=best,
                               pred_bN=None if th['b'] is None else float(th['b'] / N))
        Z1 = F - C['MFM1']
        r['JN_minus_J_M1'] = dict(est=float(Z1.mean() - th['J']), se=float(Z1.std(ddof=1) / np.sqrt(len(Z1))))
        r['sd_residual'] = {c: float(np.std(F - C[c], ddof=1)) for c in ['MFM1', 'M2'] if c in C}
        res['N'][str(N)] = r
    Nall = sorted(data)
    res['slopes'] = {c: {str(nm): slope_ci(Nall, data, c, nm) for nm in [1000, 3162, 10000]} for c in ['MFM1', 'M2', 'frozen_k']}
    return res
