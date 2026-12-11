
"""Numba engine: N-agent ABM with coupled mean-field shadow agents (common random numbers)."""
import numpy as np
from numba import njit

def pack_rows(mats, n):
    """List over t of csr (n x n) -> padded (T, n+1) ptr, (T, nnzmax) idx, (T, nnzmax) cumulative probs."""
    T = len(mats); nnz = max(M.nnz for M in mats)
    ptr = np.zeros((T, n + 1), np.int64); idx = np.zeros((T, max(nnz,1)), np.int64); cum = np.zeros((T, max(nnz,1)))
    for t, M in enumerate(mats):
        M = M.tocsr(); M.sort_indices()
        ptr[t] = M.indptr; idx[t, :M.nnz] = M.indices
        for x in range(n):
            s, e = M.indptr[x], M.indptr[x + 1]
            c = np.cumsum(M.data[s:e])
            if e > s: c[-1] = 1.0 + 1e-12
            cum[t, s:e] = c
    return ptr, idx, cum

@njit(cache=True, inline='always')
def _draw(ptr, idx, cum, t, x, u):
    s = ptr[t, x]; e = ptr[t, x + 1]
    for j in range(s, e):
        if u < cum[t, j]:
            return idx[t, j]
    return idx[t, e - 1]

@njit(cache=False)
def simulate(N, R, seed, T, n, pdim, m0cum, Aptr, Aidx, Acum, Bptr, Bidx, Bcum,
             pref, mref, etabar, W, Weta, cnaive, hM, AhM, BhM, kM, m0,
             envp, phif, draweta, par, ipar, store_counts):
    np.random.seed(seed)
    L = W.shape[0]
    pd = max(pdim, 1)
    F = np.zeros(R); Ft = np.zeros((R, T + 1)); Y = np.zeros((R, L)); Pt = np.zeros((R, T + 1))
    M = np.zeros(R); D = np.zeros((R, T + 1))
    if store_counts:
        CR = np.zeros((R, T + 1, n), np.int32); CS = np.zeros((R, T + 1, n), np.int32); ET = np.zeros((R, T, pd))
    else:
        CR = np.zeros((1, 1, 1), np.int32); CS = np.zeros((1, 1, 1), np.int32); ET = np.zeros((1, 1, 1))
    X = np.zeros(N, np.int64); Xb = np.zeros(N, np.int64)
    cnt = np.zeros(n); cntb = np.zeros(n); nu = np.zeros(n); nub = np.zeros(n)
    p = np.zeros(n); eta = np.zeros(pd)
    for r in range(R):
        for i in range(N):
            u = np.random.random(); j = 0
            while j < n - 1 and u >= m0cum[j]:
                j += 1
            X[i] = j; Xb[i] = j
        for t in range(T + 1):
            cnt[:] = 0.0; cntb[:] = 0.0; nd = 0
            for i in range(N):
                cnt[X[i]] += 1.0; cntb[Xb[i]] += 1.0
                if X[i] != Xb[i]: nd += 1
            D[r, t] = nd / N
            for x in range(n):
                nu[x] = cnt[x] / N; nub[x] = cntb[x] / N
            if store_counts:
                for x in range(n):
                    CR[r, t, x] = int(cnt[x]); CS[r, t, x] = int(cntb[x])
            # martingale CV: increment h_t . nu_t - E[h_t . nu_t | F_{t-1}] handled below; initial term
            if t == 0:
                for x in range(n):
                    M[r] += hM[0, x] * (nu[x] - m0[x])
            if t < T:
                if pdim > 0:
                    draweta(t, N, par, ipar, eta)
                    if store_counts:
                        for j in range(pd): ET[r, t, j] = eta[j]
                else:
                    eta[:] = 0.0
                envp(t, nu, eta, par, ipar, p)
            c = phif(t, nu, eta, par, ipar)
            F[r] += c; Ft[r, t] = c
            # shadow controls
            for l in range(L):
                s = 0.0
                for x in range(n):
                    s += W[l, t, x] * (nub[x] - mref[t, x])
                Y[r, l] += s
            s = 0.0
            for x in range(n):
                s += cnaive[t, x] * (nub[x] - mref[t, x])
            Pt[r, t] = s
            if t < T:
                if pdim > 0:
                    for l in range(L):
                        for j in range(pdim):
                            Y[r, l] += Weta[l, t, j] * (eta[j] - etabar[t, j])
                    for j in range(pdim):
                        M[r] += kM[t, j] * (eta[j] - etabar[t, j])
                # conditional expectation of h_{t+1}.nu_{t+1} given (F_t, eta_t)
                ce = 0.0
                for x in range(n):
                    ce += nu[x] * (p[x] * AhM[t, x] + (1.0 - p[x]) * BhM[t, x])
                M[r] -= ce
                for i in range(N):
                    u1 = np.random.random(); u2 = np.random.random()
                    x = X[i]
                    if u1 < p[x]:
                        X[i] = _draw(Aptr, Aidx, Acum, t, x, u2)
                    else:
                        X[i] = _draw(Bptr, Bidx, Bcum, t, x, u2)
                    xb = Xb[i]
                    if u1 < pref[t, xb]:
                        Xb[i] = _draw(Aptr, Aidx, Acum, t, xb, u2)
                    else:
                        Xb[i] = _draw(Bptr, Bidx, Bcum, t, xb, u2)
                # add h_{t+1}.nu_{t+1}
                for x in range(n): cnt[x] = 0.0
                for i in range(N): cnt[X[i]] += 1.0
                s = 0.0
                for x in range(n): s += hM[t + 1, x] * cnt[x] / N
                M[r] += s
    return F, Ft, Y, Pt, M, D, CR, CS, ET

@njit(cache=False)
def simulate_plain(N, R, seed, T, n, pdim, m0cum, Aptr, Aidx, Acum, Bptr, Bidx, Bcum,
                   envp, phif, draweta, par, ipar):
    """Plain ABM (no shadows, no controls) for timing comparisons."""
    np.random.seed(seed)
    pd = max(pdim, 1)
    F = np.zeros(R)
    X = np.zeros(N, np.int64); cnt = np.zeros(n); nu = np.zeros(n); p = np.zeros(n); eta = np.zeros(pd)
    for r in range(R):
        for i in range(N):
            u = np.random.random(); j = 0
            while j < n - 1 and u >= m0cum[j]:
                j += 1
            X[i] = j
        for t in range(T + 1):
            cnt[:] = 0.0
            for i in range(N): cnt[X[i]] += 1.0
            for x in range(n): nu[x] = cnt[x] / N
            if t < T:
                if pdim > 0: draweta(t, N, par, ipar, eta)
                envp(t, nu, eta, par, ipar, p)
            F[r] += phif(t, nu, eta, par, ipar)
            if t < T:
                for i in range(N):
                    u1 = np.random.random(); u2 = np.random.random(); x = X[i]
                    if u1 < p[x]:
                        X[i] = _draw(Aptr, Aidx, Acum, t, x, u2)
                    else:
                        X[i] = _draw(Bptr, Bidx, Bcum, t, x, u2)
    return F


@njit(cache=False)
def simulate_mfm(N, R, seed, T, n, pdim, m0cum, Aptr, Aidx, Acum, Bptr, Bidx, Bcum,
                 hM, AhM, BhM, kM, etabar, m0, envp, phif, draweta, par, ipar):
    """ABM plus the first-order mean-field martingale control only (no shadow agents)."""
    np.random.seed(seed)
    pd = max(pdim, 1)
    F = np.zeros(R); M = np.zeros(R)
    X = np.zeros(N, np.int64); cnt = np.zeros(n); nu = np.zeros(n); p = np.zeros(n); eta = np.zeros(pd)
    for r in range(R):
        for i in range(N):
            u = np.random.random(); j = 0
            while j < n - 1 and u >= m0cum[j]:
                j += 1
            X[i] = j
        for t in range(T + 1):
            cnt[:] = 0.0
            for i in range(N): cnt[X[i]] += 1.0
            for x in range(n): nu[x] = cnt[x] / N
            if t == 0:
                for x in range(n): M[r] += hM[0, x] * (nu[x] - m0[x])
            else:
                for x in range(n): M[r] += hM[t, x] * nu[x]
            if t < T:
                if pdim > 0:
                    draweta(t, N, par, ipar, eta)
                    for j in range(pdim): M[r] += kM[t, j] * (eta[j] - etabar[t, j])
                envp(t, nu, eta, par, ipar, p)
                for x in range(n): M[r] -= nu[x] * (p[x] * AhM[t, x] + (1.0 - p[x]) * BhM[t, x])
            F[r] += phif(t, nu, eta, par, ipar)
            if t < T:
                for i in range(N):
                    u1 = np.random.random(); u2 = np.random.random(); x = X[i]
                    if u1 < p[x]:
                        X[i] = _draw(Aptr, Aidx, Acum, t, x, u2)
                    else:
                        X[i] = _draw(Bptr, Bidx, Bcum, t, x, u2)
    return F, M


@njit(cache=False)
def simulate_shadow_lr(N, R, seed, T, n, pdim, m0cum, Aptr, Aidx, Acum, Bptr, Bidx, Bcum,
                       pref, mref, etabar, Wg, Wk, envp, phif, draweta, par, ipar):
    """Agent-based simulator plus the LR shadow control only (lean build used for timing): shadow agents use the
    same uniforms and the deterministic reference event probabilities pref; Y = sum_t <nubar_t - mref_t, g_t>
    + sum_t k_t.(eta_t - etabar_t)."""
    np.random.seed(seed)
    pd = max(pdim, 1)
    F = np.zeros(R); Y = np.zeros(R)
    X = np.zeros(N, np.int64); Xb = np.zeros(N, np.int64)
    cnt = np.zeros(n); cntb = np.zeros(n); nu = np.zeros(n); p = np.zeros(n); eta = np.zeros(pd)
    for r in range(R):
        for i in range(N):
            u = np.random.random(); j = 0
            while j < n - 1 and u >= m0cum[j]:
                j += 1
            X[i] = j; Xb[i] = j
        for t in range(T + 1):
            cnt[:] = 0.0; cntb[:] = 0.0
            for i in range(N):
                cnt[X[i]] += 1.0; cntb[Xb[i]] += 1.0
            for x in range(n):
                nu[x] = cnt[x] / N
                Y[r] += Wg[t, x] * (cntb[x] / N - mref[t, x])
            if t < T:
                if pdim > 0:
                    draweta(t, N, par, ipar, eta)
                    for j in range(pdim):
                        Y[r] += Wk[t, j] * (eta[j] - etabar[t, j])
                envp(t, nu, eta, par, ipar, p)
            F[r] += phif(t, nu, eta, par, ipar)
            if t < T:
                for i in range(N):
                    u1 = np.random.random(); u2 = np.random.random()
                    x = X[i]
                    if u1 < p[x]:
                        X[i] = _draw(Aptr, Aidx, Acum, t, x, u2)
                    else:
                        X[i] = _draw(Bptr, Bidx, Bcum, t, x, u2)
                    xb = Xb[i]
                    if u1 < pref[t, xb]:
                        Xb[i] = _draw(Aptr, Aidx, Acum, t, xb, u2)
                    else:
                        Xb[i] = _draw(Bptr, Bidx, Bcum, t, xb, u2)
    return F, Y
