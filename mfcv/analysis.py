
"""Estimators, variance-reduction factors, bootstrap intervals, and the second-order mean-field martingale control."""
import numpy as np

def crossfit(F, X, folds=2, seed=0):
    """Control-variate residual outputs with beta fitted on the other fold(s) (out-of-sample)."""
    R = len(F); X = np.asarray(X).reshape(R, -1)
    rng = np.random.default_rng(seed); idx = rng.permutation(R); parts = np.array_split(idx, folds)
    Z = np.empty(R)
    for k in range(folds):
        te = parts[k]; tr = np.concatenate([parts[j] for j in range(folds) if j != k])
        Xc = X[tr] - X[tr].mean(0); Fc = F[tr] - F[tr].mean()
        beta = np.linalg.lstsq(Xc, Fc, rcond=None)[0]
        Z[te] = F[te] - X[te] @ beta   # controls have known mean zero
    return Z

def vrf(F, Z, B=400, seed=1):
    R = len(F); rng = np.random.default_rng(seed)
    v = np.var(Z, ddof=1) / np.var(F, ddof=1)
    bs = np.empty(B)
    for b in range(B):
        i = rng.integers(0, R, R); bs[b] = np.var(Z[i], ddof=1) / np.var(F[i], ddof=1)
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return float(v), float(lo), float(hi)

def hessians(model, m, P, lin, adj, fd=1e-5):
    """Second-order expansion H_t of the mean-field cost-to-go functional around the flow m."""
    from . import core as C
    T, n = model.T, model.n; eb = lambda t: model.eta_mean(min(t, T - 1))
    def jac_p(t, nu):
        J = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = fd
            J[:, j] = (model.p(t, nu + e, eb(t)) - model.p(t, nu - e, eb(t))) / (2 * fd)
        return J
    def grad_phi(t, nu):
        g = np.zeros(n)
        for j in range(n):
            e = np.zeros(n); e[j] = fd
            g[j] = (model.phi(t, nu + e, eb(t)) - model.phi(t, nu - e, eb(t))) / (2 * fd)
        return g
    H = np.zeros((T + 1, n, n))
    def hess_phi(t):
        Hm = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = fd
            Hm[:, j] = (grad_phi(t, m[t] + e) - grad_phi(t, m[t] - e)) / (2 * fd)
        return 0.5 * (Hm + Hm.T)
    H[T] = hess_phi(T)
    for t in range(T - 1, -1, -1):
        Dp = lin['Dp'][t]
        Hp = np.zeros((n, n, n))   # Hp[x,i,j] = d2 p_x / d nu_i d nu_j
        for j in range(n):
            e = np.zeros(n); e[j] = fd
            Hp[:, :, j] = (jac_p(t, m[t] + e) - jac_p(t, m[t] - e)) / (2 * fd)
        u = adj['Ah'][t] - adj['Bh'][t]
        Mt = Dp * u[:, None]
        Mt = Mt + Mt.T + np.einsum('x,x,xij->ij', m[t], u, Hp)
        J = C.jacobian(model, m, P, lin, t)
        H[t] = hess_phi(t) + J @ H[t + 1] @ J.T + Mt
        H[t] = 0.5 * (H[t] + H[t].T)
    return H

def mfm2_correction(model, m, H, CR, N):
    """Second-order martingale term Q per replication from stored real occupation counts CR (R, T+1, n)."""
    T, n = model.T, model.n
    nu = CR.astype(float) / N
    R = nu.shape[0]
    Q = np.zeros(R)
    S0 = np.diag(model.m0) - np.outer(model.m0, model.m0)
    d0 = nu[:, 0] - m[0]
    Q += 0.5 * (np.einsum('ri,ij,rj->r', d0, H[0], d0) - np.trace(H[0] @ S0) / N)
    eta = np.zeros(max(model.pdim, 1))
    for t in range(T):
        A = model.A[t].toarray(); B = model.B[t].toarray(); Hn = H[t + 1]
        p = np.array([model.p(t, nu[r, t], eta) for r in range(R)])
        mu = (nu[:, t] * p) @ A + (nu[:, t] * (1 - p)) @ B          # E[nu_{t+1} | F_t]
        dmu = mu - m[t + 1]
        dA = np.einsum('xy,yz,xz->x', A, Hn, A); dB = np.einsum('xy,yz,xz->x', B, Hn, B); dAB = np.einsum('xy,yz,xz->x', A, Hn, B)
        KHK = p ** 2 * dA + 2 * p * (1 - p) * dAB + (1 - p) ** 2 * dB          # (K_x H K_x^T) per x
        trace = mu @ np.diag(Hn) - np.sum(nu[:, t] * KHK, axis=1)
        cond = np.einsum('ri,ij,rj->r', dmu, Hn, dmu) + trace / N
        d1 = nu[:, t + 1] - m[t + 1]
        Q += 0.5 * (np.einsum('ri,ij,rj->r', d1, Hn, d1) - cond)
    return Q

def slope(Ns, v):
    Ns = np.log(np.asarray(Ns, float)); v = np.log(np.asarray(v, float))
    b = np.polyfit(Ns, v, 1)
    return float(b[0])
