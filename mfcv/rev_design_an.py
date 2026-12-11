"""Analysis of E3r: reference good sets with uncertainty, mean-field choices, equal-allocation selection by
resampling from independent pools recentred at the reference means, CRN pools, and the KN fully sequential
procedure (Kim and Nelson 2001) with and without the control."""
import os, json
import numpy as np
from numba import njit

BUDGETS = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def reference(outdir, prefix, N, tols=(5e-4, 1e-3, 5e-3)):
    ref = json.load(open(os.path.join(outdir, f'{prefix}_ref_N{N}.json')))
    prep = {round(r['theta'], 6): r for r in json.load(open(os.path.join(outdir, f'{prefix}_prep.json')))}
    th = np.array([r['theta'] for r in ref]); mu = np.array([r['mean'][2] for r in ref]); se = np.array([r['se'][2] for r in ref])
    JMF = np.array([prep[round(t, 6)]['J_MF'] for t in th]); b = np.array([prep[round(t, 6)]['b'] for t in th])
    ib = int(np.argmin(mu)); gap = mu - mu[ib]; segap = np.sqrt(se ** 2 + se[ib] ** 2); segap[ib] = 0.0
    out = dict(N=N, thetas=th.tolist(), mu=mu.tolist(), se=se.tolist(), best=float(th[ib]), R_ref=ref[0]['R'],
               mf=float(th[np.argmin(JMF)]), mfb=float(th[np.argmin(JMF + b / N)]))
    out['regret_mf'] = [float(gap[np.argmin(JMF)]), float(segap[np.argmin(JMF)])]
    out['regret_mfb'] = [float(gap[np.argmin(JMF + b / N)]), float(segap[np.argmin(JMF + b / N)])]
    out['bias'] = (mu - JMF).tolist(); out['pred_bias'] = (b / N).tolist()
    sets = {}
    for tol in tols:
        tl = tol * mu.min()
        certain = (gap + 1.96 * segap <= tl); bad = (gap - 1.96 * segap > tl)
        sets[str(tol)] = dict(tol_abs=float(tl), good=th[gap <= tl].tolist(), certain_good=th[certain].tolist(),
                              ambiguous=th[~certain & ~bad].tolist())
    out['sets'] = sets
    # second-best gap and its uncertainty
    order = np.argsort(mu); out['runner_up'] = float(th[order[1]]); out['gap_runner_up'] = [float(gap[order[1]]), float(segap[order[1]])]
    return out


def equal_alloc(pool_F, pool_C, mu, good, best, rng, B=2000, budgets=BUDGETS, paired=False):
    """pool_*: k x R arrays (recentred at the reference means). Returns PGS, PCS, mean regret per budget."""
    k, R = pool_F.shape
    gaps = mu - mu.min()
    res = {}
    for n in budgets:
        out = {}
        for lab, P in [('plain', pool_F), ('cv', pool_C)]:
            gs = cs = 0; rg = 0.0
            for _ in range(B):
                if paired:
                    idx = rng.integers(0, R, n); m = P[:, idx].mean(1)
                else:
                    idx = rng.integers(0, R, (k, n)); m = np.take_along_axis(P, idx, 1).mean(1)
                i = int(np.argmin(m)); gs += good[i]; cs += (i == best); rg += gaps[i]
            out[lab] = dict(PGS=gs / B, PGS_ci=wilson(gs, B), PCS=cs / B, regret=rg / B)
        res[str(n)] = out
    return res


def first_budget(res, lab, target=0.9):
    for n in BUDGETS:
        if res[str(n)][lab]['PGS'] >= target:
            return n
    return None


@njit(cache=True)
def _kn(X, delta, h2, n0, rmax):
    """KN for minimisation on a k x rmax array of observations (column r = r-th observation of every system).
    Returns (selected index, number of stages r at termination, total observations)."""
    k = X.shape[0]
    alive = np.ones(k, np.bool_)
    S2 = np.zeros((k, k))
    for i in range(k):
        for l in range(k):
            if i != l:
                m = 0.0
                for j in range(n0):
                    m += X[i, j] - X[l, j]
                m /= n0
                s = 0.0
                for j in range(n0):
                    d = X[i, j] - X[l, j] - m
                    s += d * d
                S2[i, l] = s / (n0 - 1)
    sums = np.zeros(k)
    for i in range(k):
        for j in range(n0):
            sums[i] += X[i, j]
    total = n0 * k
    r = n0
    while True:
        nalive = 0
        for i in range(k):
            if alive[i]:
                nalive += 1
        if nalive == 1 or r >= rmax:
            break
        elim = np.zeros(k, np.bool_)
        for i in range(k):
            if not alive[i]:
                continue
            for l in range(k):
                if l == i or not alive[l]:
                    continue
                W = max(0.0, delta / (2.0 * r) * (h2 * S2[i, l] / (delta * delta) - r))
                if sums[i] / r > sums[l] / r + W:
                    elim[i] = True
                    break
        for i in range(k):
            if elim[i]:
                alive[i] = False
        nalive = 0
        for i in range(k):
            if alive[i]:
                nalive += 1
        if nalive == 1:
            break
        for i in range(k):
            if alive[i]:
                sums[i] += X[i, r]
                total += 1
        r += 1
    best = -1; bm = 1e300
    for i in range(k):
        if alive[i] and sums[i] / r < bm:
            bm = sums[i] / r; best = i
    return best, r, total


def kn_study(pool, mu, good, best, delta, rng, reps=400, n0=10, alpha=0.1, rmax=40000, paired=False):
    k, R = pool.shape
    h2 = (n0 - 1) * ((2 * alpha / (k - 1)) ** (-2.0 / (n0 - 1)) - 1)
    gaps = mu - mu.min(); sel = []; tot = []; capped = 0; gs = cs = 0; rg = 0.0
    for _ in range(reps):
        if paired:
            idx = rng.integers(0, R, rmax); X = np.ascontiguousarray(pool[:, idx])
        else:
            idx = rng.integers(0, R, (k, rmax)); X = np.ascontiguousarray(np.take_along_axis(pool, idx, 1))
        i, r, t = _kn(X, delta, h2, n0, rmax)
        capped += r >= rmax; tot.append(t); gs += good[i]; cs += (i == best); rg += gaps[i]
    return dict(PGS=gs / reps, PGS_ci=wilson(gs, reps), PCS=cs / reps, regret=rg / reps, mean_total=float(np.mean(tot)),
                median_total=float(np.median(tot)), capped=capped / reps, h2=float(h2), reps=reps)
