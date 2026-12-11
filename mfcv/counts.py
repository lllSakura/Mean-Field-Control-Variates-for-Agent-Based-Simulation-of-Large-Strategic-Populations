"""Exact occupation-count simulator for the two-branch population model.

Given the current counts c and input eta, agents in state x move independently with the same row K_t(x,.)
(eq. (1) of the paper), so the vector of destinations of the c_x agents in x is Multinomial(c_x, K_t(x,.)) and
the next counts are the sum of these vectors over x. With the two-branch kernel this is drawn as
  e_x ~ Binomial(c_x, p_x)            (agents in x that experience the event)
  Multinomial(e_x, A_t(x,.)) + Multinomial(c_x - e_x, B_t(x,.))
by sequential conditional binomials. The occupation process, the output F_N and every count-based control
have exactly the same joint law as under the agent-by-agent simulator (engine.py); only shadow agents,
which need individual identities, are not available here.

Controls computed online (all from counts):
  * first-order martingale controls for L weight sets (h, A h, B h, k) on the same path, stored by component
    (initial, input, transition) so that ablations (input only, frozen-environment weights, perturbed weights)
    are evaluated on common paths;
  * the second-order term Q of M^(2) (eq. (12)) when H is supplied (models without exogenous inputs).
"""
import numpy as np
from numba import njit


def probs_from_cum(ptr, idx, cum):
    """Recover row probabilities from the packed cumulative arrays of engine.pack_rows."""
    T, n1 = ptr.shape
    pr = np.zeros_like(cum)
    for t in range(T):
        for x in range(n1 - 1):
            s, e = ptr[t, x], ptr[t, x + 1]
            prev = 0.0
            for j in range(s, e):
                c = min(cum[t, j], 1.0)
                pr[t, j] = c - prev
                prev = c
            if e > s:
                pr[t, e - 1] = max(0.0, 1.0 - (prev - pr[t, e - 1]))
    return pr


@njit(cache=True, inline='always')
def _spread(k, t, x, ptr, idx, pr, out):
    """Add Multinomial(k, row x) to out by sequential conditional binomials."""
    if k <= 0:
        return
    s = ptr[t, x]; e = ptr[t, x + 1]
    rem = k; left = 1.0
    for j in range(s, e):
        if rem <= 0:
            break
        q = pr[t, j]
        if j == e - 1 or left <= q:
            out[idx[t, j]] += rem
            rem = 0
            break
        b = np.random.binomial(rem, min(1.0, q / left))
        out[idx[t, j]] += b
        rem -= b
        left -= q


@njit(cache=True)
def sim_counts(N, R, seed, T, n, pdim, m0, Aptr, Aidx, Apr, Bptr, Bidx, Bpr,
               Wh, WAh, WBh, Wk, etabar,
               do2, H, dA, dB, dAB, mref,
               envp, phif, draweta, par, ipar, store, wantF):
    """Returns F (R,), MC (R, L, 3) control components [initial, input, transition] for each weight set,
    Q (R,) second-order term (zero unless do2), C (R, T+1, n) int32 counts if store else dummy,
    EV (R, T, pd) inputs if store else dummy, Ft (R, T+1) per-period costs if wantF else dummy."""
    np.random.seed(seed)
    L = Wh.shape[0]; pd = max(pdim, 1)
    F = np.zeros(R); MC = np.zeros((R, L, 3)); Q = np.zeros(R)
    if store:
        C = np.zeros((R, T + 1, n), np.int32); EV = np.zeros((R, T, pd))
    else:
        C = np.zeros((1, 1, 1), np.int32); EV = np.zeros((1, 1, 1))
    Ft = np.zeros((R, T + 1)) if wantF else np.zeros((1, 1))
    c = np.zeros(n, np.int64); cn = np.zeros(n, np.int64)
    nu = np.zeros(n); p = np.zeros(n); eta = np.zeros(pd)
    mu = np.zeros(n); dmu = np.zeros(n); d1 = np.zeros(n)
    condq = 0.0
    for r in range(R):
        # initial counts ~ Multinomial(N, m0)
        rem = N; left = 1.0
        for x in range(n):
            c[x] = 0
        for x in range(n):
            if rem <= 0:
                break
            q = m0[x]
            if x == n - 1 or left <= q:
                c[x] = rem; rem = 0; break
            if q > 0.0:
                b = np.random.binomial(rem, min(1.0, q / left)); c[x] = b; rem -= b
            left -= q
        for t in range(T + 1):
            for x in range(n):
                nu[x] = c[x] / N
            if store:
                for x in range(n):
                    C[r, t, x] = c[x]
            if t == 0:
                for l in range(L):
                    s = 0.0
                    for x in range(n):
                        s += Wh[l, 0, x] * (nu[x] - m0[x])
                    MC[r, l, 0] += s
                if do2:
                    q0 = 0.0; tr0 = 0.0
                    for i in range(n):
                        di = nu[i] - m0[i]
                        for j in range(n):
                            q0 += di * H[0, i, j] * (nu[j] - m0[j])
                        tr0 += H[0, i, i] * m0[i]
                        for j in range(n):
                            tr0 -= H[0, i, j] * m0[i] * m0[j]
                    Q[r] += 0.5 * (q0 - tr0 / N)
            if t < T:
                if pdim > 0:
                    draweta(t, N, par, ipar, eta)
                    if store:
                        for j in range(pd):
                            EV[r, t, j] = eta[j]
                else:
                    eta[:] = 0.0
                envp(t, nu, eta, par, ipar, p)
            ct = phif(t, nu, eta, par, ipar)
            F[r] += ct
            if wantF:
                Ft[r, t] = ct
            if t < T:
                for l in range(L):
                    s = 0.0
                    for j in range(pdim):
                        s += Wk[l, t, j] * (eta[j] - etabar[t, j])
                    MC[r, l, 1] += s
                    s = 0.0
                    for x in range(n):
                        s += nu[x] * (p[x] * WAh[l, t, x] + (1.0 - p[x]) * WBh[l, t, x])
                    MC[r, l, 2] -= s
                if do2:
                    # conditional mean mu = nu K and conditional trace term
                    for y in range(n):
                        mu[y] = 0.0
                    trk = 0.0
                    for x in range(n):
                        if nu[x] == 0.0:
                            continue
                        px = p[x]
                        for j in range(Aptr[t, x], Aptr[t, x + 1]):
                            mu[Aidx[t, j]] += nu[x] * px * Apr[t, j]
                        for j in range(Bptr[t, x], Bptr[t, x + 1]):
                            mu[Bidx[t, j]] += nu[x] * (1.0 - px) * Bpr[t, j]
                        trk += nu[x] * (px * px * dA[t, x] + 2.0 * px * (1.0 - px) * dAB[t, x] + (1.0 - px) * (1.0 - px) * dB[t, x])
                    qm = 0.0; tr = 0.0
                    for i in range(n):
                        dmu[i] = mu[i] - mref[t + 1, i]
                    for i in range(n):
                        tr += mu[i] * H[t + 1, i, i]
                        if dmu[i] != 0.0:
                            for j in range(n):
                                qm += dmu[i] * H[t + 1, i, j] * dmu[j]
                    condq = qm + (tr - trk) / N
                # transition
                for x in range(n):
                    cn[x] = 0
                for x in range(n):
                    cx = c[x]
                    if cx == 0:
                        continue
                    ev = np.random.binomial(cx, min(1.0, max(0.0, p[x])))
                    _spread(ev, t, x, Aptr, Aidx, Apr, cn)
                    _spread(cx - ev, t, x, Bptr, Bidx, Bpr, cn)
                for x in range(n):
                    c[x] = cn[x]
                for l in range(L):
                    s = 0.0
                    for x in range(n):
                        s += Wh[l, t + 1, x] * c[x]
                    MC[r, l, 2] += s / N
                if do2:
                    for i in range(n):
                        d1[i] = c[i] / N - mref[t + 1, i]
                    q1 = 0.0
                    for i in range(n):
                        if d1[i] != 0.0:
                            for j in range(n):
                                q1 += d1[i] * H[t + 1, i, j] * d1[j]
                    Q[r] += 0.5 * (q1 - condq)
    return F, MC, Q, C, EV, Ft


@njit(cache=True)
def sim_counts_plain(N, R, seed, T, n, pdim, m0, Aptr, Aidx, Apr, Bptr, Bidx, Bpr, envp, phif, draweta, par, ipar):
    """Count simulator without any control (timing baseline)."""
    np.random.seed(seed)
    pd = max(pdim, 1)
    F = np.zeros(R)
    c = np.zeros(n, np.int64); cn = np.zeros(n, np.int64)
    nu = np.zeros(n); p = np.zeros(n); eta = np.zeros(pd)
    for r in range(R):
        rem = N; left = 1.0
        for x in range(n):
            c[x] = 0
        for x in range(n):
            if rem <= 0:
                break
            q = m0[x]
            if x == n - 1 or left <= q:
                c[x] = rem; rem = 0; break
            if q > 0.0:
                b = np.random.binomial(rem, min(1.0, q / left)); c[x] = b; rem -= b
            left -= q
        for t in range(T + 1):
            for x in range(n):
                nu[x] = c[x] / N
            if t < T:
                if pdim > 0:
                    draweta(t, N, par, ipar, eta)
                envp(t, nu, eta, par, ipar, p)
            F[r] += phif(t, nu, eta, par, ipar)
            if t < T:
                for x in range(n):
                    cn[x] = 0
                for x in range(n):
                    cx = c[x]
                    if cx == 0:
                        continue
                    ev = np.random.binomial(cx, min(1.0, max(0.0, p[x])))
                    _spread(ev, t, x, Aptr, Aidx, Apr, cn)
                    _spread(cx - ev, t, x, Bptr, Bidx, Bpr, cn)
                for x in range(n):
                    c[x] = cn[x]
    return F


def weight_set(d, h, k=None):
    """Online arrays (h, A h, B h, k) for an arbitrary deterministic weight sequence h (T+1, n), using the
    TRUE deployed kernels packed in the simulator inputs d (so that centring stays exact)."""
    T, n, pd = int(d['T']), int(d['n']), max(int(d['pdim']), 1)
    Apr = probs_from_cum(d['Aptr'], d['Aidx'], d['Acum']); Bpr = probs_from_cum(d['Bptr'], d['Bidx'], d['Bcum'])
    Ah = np.zeros((T, n)); Bh = np.zeros((T, n))
    for t in range(T):
        for x in range(n):
            s, e = d['Aptr'][t, x], d['Aptr'][t, x + 1]
            Ah[t, x] = Apr[t, s:e] @ h[t + 1, d['Aidx'][t, s:e]]
            s, e = d['Bptr'][t, x], d['Bptr'][t, x + 1]
            Bh[t, x] = Bpr[t, s:e] @ h[t + 1, d['Bidx'][t, s:e]]
    k = np.zeros((T, pd)) if k is None else np.asarray(k, float).reshape(T, pd)
    return np.ascontiguousarray(h), Ah, Bh, k


def stack_sets(sets):
    Wh = np.ascontiguousarray(np.stack([s[0] for s in sets]))
    WA = np.ascontiguousarray(np.stack([s[1] for s in sets]))
    WB = np.ascontiguousarray(np.stack([s[2] for s in sets]))
    Wk = np.ascontiguousarray(np.stack([s[3] for s in sets]))
    return Wh, WA, WB, Wk


def h2_diags(d, H):
    """Diagonals of A H_{t+1} A^T, B H B^T and A H B^T per state (precomputation of the conditional trace)."""
    T, n = int(d['T']), int(d['n'])
    Apr = probs_from_cum(d['Aptr'], d['Aidx'], d['Acum']); Bpr = probs_from_cum(d['Bptr'], d['Bidx'], d['Bcum'])
    dA = np.zeros((T, n)); dB = np.zeros((T, n)); dAB = np.zeros((T, n))
    for t in range(T):
        Hn = H[t + 1]
        for x in range(n):
            sa, ea = d['Aptr'][t, x], d['Aptr'][t, x + 1]; sb, eb = d['Bptr'][t, x], d['Bptr'][t, x + 1]
            ia, pa = d['Aidx'][t, sa:ea], Apr[t, sa:ea]; ib, pb = d['Bidx'][t, sb:eb], Bpr[t, sb:eb]
            dA[t, x] = pa @ Hn[np.ix_(ia, ia)] @ pa
            dB[t, x] = pb @ Hn[np.ix_(ib, ib)] @ pb
            dAB[t, x] = pa @ Hn[np.ix_(ia, ib)] @ pb
    return dA, dB, dAB


def run(d, mod, N, R, seed, sets, H=None, store=False, wantF=False):
    """Convenience wrapper. sets: list of weight_set tuples. H: (T+1, n, n) for M^(2) (pdim must be 0)."""
    T, n, pdim = int(d['T']), int(d['n']), int(d['pdim'])
    Apr = probs_from_cum(d['Aptr'], d['Aidx'], d['Acum']); Bpr = probs_from_cum(d['Bptr'], d['Bidx'], d['Bcum'])
    Wh, WA, WB, Wk = stack_sets(sets)
    if H is not None:
        dA, dB, dAB = h2_diags(d, H); Hh = np.ascontiguousarray(H); do2 = True
    else:
        dA = dB = dAB = np.zeros((1, 1)); Hh = np.zeros((1, 1, 1)); do2 = False
    return sim_counts(N, R, seed, T, n, pdim, d['m0'], d['Aptr'], d['Aidx'], Apr, d['Bptr'], d['Bidx'], Bpr,
                      Wh, WA, WB, Wk, d['etabar'], do2, Hh, dA, dB, dAB, d['mref'],
                      mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'], store, wantF)
