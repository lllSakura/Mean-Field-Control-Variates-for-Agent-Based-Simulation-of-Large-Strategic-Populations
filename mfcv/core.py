
"""Core numerics for mean-field control variates in finite-state agent-based models.

Two-branch agent step: an agent in state x at time t experiences an environment-dependent
event with probability p_t(x; e_t); with the event its next state is drawn from row x of A_t,
otherwise from row x of B_t. The environment e_t is a function of the empirical occupation
measure nu_t and of an exogenous aggregate input eta_t with known mean. Uniforms (U1,U2) drive
(event, choice) by inverse-CDF, which defines the synchronous coupling of shadow agents.
"""
import numpy as np
import scipy.sparse as sp
from math import erf, sqrt, pi, exp

class TwoBranchModel:
    # subclasses must set: n, T, pdim, m0 (n,), A (list of csr), B (list of csr), par, ipar
    # and numba callables envp(t,nu,eta,par,ipar,pout), phif(t,nu,eta,par,ipar), draweta(t,N,par,ipar,out)
    # plus cnaive(t, nu, eta) -> per-agent cost vector at the given environment, eta_mean(t), eta_cov(t)
    def p(self, t, nu, eta):
        out = np.zeros(self.n); self.envp(t, np.ascontiguousarray(nu, dtype=np.float64), np.ascontiguousarray(eta, dtype=np.float64), self.par, self.ipar, out); return out
    def phi(self, t, nu, eta):
        return self.phif(t, np.ascontiguousarray(nu, dtype=np.float64), np.ascontiguousarray(eta, dtype=np.float64), self.par, self.ipar)
    def eta_mean(self, t): return np.zeros(max(self.pdim, 1))
    def eta_cov(self, t): return np.zeros((max(self.pdim, 1),) * 2)
    def step_measure(self, t, nu, p):
        return (nu * p) @ self.A[t] + (nu * (1 - p)) @ self.B[t]
    def kernel(self, t, p):
        return sp.diags(p) @ self.A[t] + sp.diags(1 - p) @ self.B[t]

def forward(model, pref=None):
    """Mean-field flow. If pref (T x n) is given, the event probabilities are fixed to pref
    (shadow law under a reference environment); otherwise they are computed from the flow."""
    T, n = model.T, model.n
    m = np.zeros((T + 1, n)); m[0] = model.m0
    P = np.zeros((T, n))
    for t in range(T):
        P[t] = model.p(t, m[t], model.eta_mean(t)) if pref is None else pref[t]
        m[t + 1] = model.step_measure(t, m[t], P[t])
    return m, P

def linearize(model, m, fd=1e-6):
    """Finite-difference derivatives of event probabilities and costs at the flow m."""
    T, n = model.T, model.n
    pd = max(model.pdim, 1)
    Dp = np.zeros((T, n, n)); Dpe = np.zeros((T, n, pd))
    gphi = np.zeros((T + 1, n)); gphie = np.zeros((T + 1, pd))
    for t in range(T + 1):
        eb = model.eta_mean(min(t, T - 1))
        for j in range(n):
            e = np.zeros(n); e[j] = fd
            gphi[t, j] = (model.phi(t, m[t] + e, eb) - model.phi(t, m[t] - e, eb)) / (2 * fd)
            if t < T:
                Dp[t, :, j] = (model.p(t, m[t] + e, eb) - model.p(t, m[t] - e, eb)) / (2 * fd)
        if model.pdim > 0:
            for j in range(pd):
                e = np.zeros(pd); e[j] = fd * max(1.0, abs(eb[j]))
                gphie[t, j] = (model.phi(t, m[t], eb + e) - model.phi(t, m[t], eb - e)) / (2 * e[j])
                if t < T:
                    Dpe[t, :, j] = (model.p(t, m[t], eb + e) - model.p(t, m[t], eb - e)) / (2 * e[j])
    return dict(Dp=Dp, Dpe=Dpe, gphi=gphi, gphie=gphie)

def adjoint(model, m, P, lin):
    """Backward recursion for the linear response h (flat derivative of the mean-field cost-to-go),
    the shadow weights g = h - K h_{+1}, the exogenous weights k, and A h, B h for the martingale CV."""
    T, n = model.T, model.n
    pd = max(model.pdim, 1)
    h = np.zeros((T + 1, n)); g = np.zeros((T + 1, n)); k = np.zeros((T, pd))
    Ah = np.zeros((T, n)); Bh = np.zeros((T, n))
    h[T] = lin['gphi'][T]; g[T] = h[T]
    for t in range(T - 1, -1, -1):
        Ah[t] = model.A[t] @ h[t + 1]; Bh[t] = model.B[t] @ h[t + 1]
        Kh = P[t] * Ah[t] + (1 - P[t]) * Bh[t]
        w = m[t] * (Ah[t] - Bh[t])
        ext = lin['Dp'][t].T @ w
        g[t] = lin['gphi'][t] + ext
        h[t] = g[t] + Kh
        k[t] = lin['gphie'][t] + lin['Dpe'][t].T @ w
    return dict(h=h, g=g, k=k, Ah=Ah, Bh=Bh)

def innov_cov(model, m, P):
    """Per-step multinomial innovation covariances Sigma_s (n x n), s = 0..T."""
    T, n = model.T, model.n
    S = [np.diag(model.m0) - np.outer(model.m0, model.m0)]
    for t in range(T):
        K = model.kernel(t, P[t])
        KD = (sp.diags(m[t]) @ K)
        S.append(np.diag(m[t + 1]) - (K.T @ KD).toarray())
    return S

def propagate_weights(model, P, W):
    """xi-representation a_s of a shadow control sum_t W_t . (nubar_t - m_t)."""
    T = model.T
    a = np.zeros_like(W); a[T] = W[T]
    for t in range(T - 1, -1, -1):
        Ka = P[t] * (model.A[t] @ a[t + 1]) + (1 - P[t]) * (model.B[t] @ a[t + 1])
        a[t] = W[t] + Ka
    return a

def asym_cov(model, m, P, adj, S, controls):
    """Asymptotic covariance of sqrt(N)*(F, Y_1..Y_L). controls: list of (W (T+1,n), Weta (T,pd) or None)."""
    T = model.T; pd = max(model.pdim, 1)
    hs = [adj['h']] + [propagate_weights(model, P, W) for (W, We) in controls]
    ks = [adj['k'].reshape(T, pd)] + [np.zeros((T, pd)) if We is None else np.asarray(We).reshape(T, pd) for (W, We) in controls]
    Hs = np.stack(hs)            # L x (T+1) x n
    Ks = np.stack(ks)            # L x T x pd
    L = Hs.shape[0]; Cm = np.zeros((L, L))
    for s in range(T + 1):
        R = Hs[:, s, :]; Cm += R @ S[s] @ R.T
    if model.pdim > 0:
        for t in range(T):
            R = Ks[:, t, :]; Cm += R @ model.eta_cov(t) @ R.T
    return Cm

def r2_from_cov(C):
    """Population multiple R^2 of the first variable on the others."""
    s = C[1:, 0]; Cyy = C[1:, 1:]
    beta = np.linalg.lstsq(Cyy, s, rcond=None)[0]
    return float(s @ beta / C[0, 0])

def jacobian(model, m, P, lin, t):
    K = model.kernel(t, P[t]).toarray()
    D = (model.A[t] - model.B[t]).toarray()
    return K + lin['Dp'][t].T @ (m[t][:, None] * D)

def z_cov(model, m, P, lin, S):
    """Covariance of the CLT fluctuation field Z_t = lim sqrt(N)(nu^N_t - m_t)."""
    T, n = model.T, model.n
    C = [S[0].copy()]
    for t in range(T):
        J = jacobian(model, m, P, lin, t)
        Cn = J.T @ C[t] @ J + S[t + 1]
        if model.pdim > 0:
            D = (model.A[t] - model.B[t]).toarray()
            Be = (lin['Dpe'][t] * m[t][:, None]).T @ D       # pd x n
            Cn = Cn + Be.T @ model.eta_cov(t) @ Be
        C.append(Cn)
    return C

def folded_mean(mu, sd):
    """E|mu + sd*G| for G standard normal."""
    if sd <= 0: return abs(mu)
    z = mu / sd
    return sd * sqrt(2 / pi) * exp(-0.5 * z * z) + mu * erf(z / sqrt(2))

def _row(Mcsr, x):
    s, e = Mcsr.indptr[x], Mcsr.indptr[x + 1]
    return Mcsr.indices[s:e], Mcsr.data[s:e]

def overlay(ia, pa, ib, pb):
    """Joint pmf of (inverse-CDF draw from row a, from row b) with a common uniform. Rows sorted by index."""
    ca = np.cumsum(pa); cb = np.cumsum(pb)
    out = {}
    i = j = 0; prev = 0.0
    while i < len(ia) and j < len(ib):
        nxt = min(ca[i], cb[j])
        w = nxt - prev
        if w > 1e-15:
            key = (int(ia[i]), int(ib[j])); out[key] = out.get(key, 0.0) + w
        prev = nxt
        if ca[i] <= nxt + 1e-15: i += 1
        if j < len(cb) and cb[j] <= nxt + 1e-15: j += 1
    return out

def predict_shadow_residual(model, m, P, lin, adj, Cz, N, eps=None, pairs=True, sdz_cache=None):
    """Leading-order Var(F_N - Y_LR) and expected decoupled fraction for the shadow LR control.
    eps: optional (T,n) offset p_true - p_ref of the reference event probabilities."""
    T, n = model.T, model.n
    h = adj['h']
    V = 0.0; dec = np.zeros(T + 1)
    w = {}  # decoupled pair masses (x_real, x_shadow) -> fraction
    for t in range(T):
        ht = h[t + 1]
        # flips of coupled agents
        new = {}
        for x in range(n):
            if m[t, x] <= 0: continue
            a = lin['Dp'][t][x]
            var = a @ Cz[t] @ a
            if model.pdim > 0:
                b = lin['Dpe'][t][x]; var += b @ model.eta_cov(t) @ b
            sd = sqrt(max(var, 0.0) / N)
            mu = 0.0 if eps is None else eps[t, x]
            if sd == 0 and mu == 0: continue
            r = folded_mean(mu, sd)
            if r <= 0: continue
            ia, pa = _row(model.A[t], x); ib, pb = _row(model.B[t], x)
            Q = overlay(ia, pa, ib, pb)
            e2 = sum(q * (ht[y] - ht[z]) ** 2 for (y, z), q in Q.items())
            V += m[t, x] * r * e2 / N
            for (y, z), q in Q.items():
                if y != z: new[(y, z)] = new.get((y, z), 0.0) + m[t, x] * r * q
        # decoupled pairs: variance contribution and propagation
        nw = dict(new)
        if pairs:
            for (x, xb), mass in w.items():
                px, pxb = P[t, x], P[t, xb]
                combos = [(min(px, pxb), 'A', 'A'), (max(0, px - pxb), 'A', 'B'), (max(0, pxb - px), 'B', 'A'), (1 - max(px, pxb), 'B', 'B')]
                # U1 order: event iff U1 < p; segments: [0,min) both A; [min,max) one A; [max,1) both B
                m1 = 0.0; m2 = 0.0; joint = {}
                for prob, ba, bb in combos:
                    if prob <= 1e-15: continue
                    Ma = model.A[t] if ba == 'A' else model.B[t]; Mb = model.A[t] if bb == 'A' else model.B[t]
                    ia, pa = _row(Ma, x); ib, pb = _row(Mb, xb)
                    for (y, z), q in overlay(ia, pa, ib, pb).items():
                        joint[(y, z)] = joint.get((y, z), 0.0) + prob * q
                for (y, z), q in joint.items():
                    d = ht[y] - ht[z]; m1 += q * d; m2 += q * d * d
                    if y != z: nw[(y, z)] = nw.get((y, z), 0.0) + mass * q
                V += mass * (m2 - m1 * m1) / N
        w = {k_: v for k_, v in nw.items() if v > 1e-16}
        dec[t + 1] = sum(w.values())
    return V, dec


def solve_policy_damped(model, iters=400, a0=0.5, tol=None):
    """Fictitious-play-type damping in policy space with step a0/sqrt(k+1); flows are self-consistent.
    Returns the history of the best-response flow residual max|m(BR(m)) - m|."""
    pol = model.uniform_policy(); model.A = model.build_A(pol); m, P = forward(model)
    hist = []
    for k in range(iters):
        br, V = model.best_response(P)
        model.A = model.build_A(br); mbr, _ = forward(model, pref=P)
        hist.append(float(np.abs(mbr - m).max()))
        if tol is not None and hist[-1] < tol: break
        a = a0 / np.sqrt(k + 1.0)
        pol = (1 - a) * pol + a * br
        model.A = model.build_A(pol); m, P = forward(model)
    model.pol = pol; model.A = model.build_A(pol); model.fp_hist = hist
    return hist

