
"""Dynamic Braess network: stochastic link exits with density-dependent travel times,
logit (entropy-regularised) mean-field equilibrium route choice, toll on the Braess link."""
import numpy as np, scipy.sparse as sp
from numba import njit
from .core import TwoBranchModel, forward

# states: 0 = waiting at origin O, 1..5 = links 0..4, 6 = arrived
# links: 0 O->A (congestible), 1 O->B (fixed), 2 A->D (fixed), 3 B->D (congestible), 4 A->B (Braess link)
TAIL = np.array([0, 0, 1, 2, 1]); HEAD = np.array([1, 2, 3, 3, 2])  # nodes O=0,A=1,B=2,D=3
OUT = {0: [0, 1], 1: [2, 4], 2: [3]}

@njit(cache=True)
def envp(t, nu, eta, par, ipar, pout):
    # par: [Tdep, a0..a4, b0..b4, P]
    Tdep = par[0]
    pout[0] = 1.0 / (Tdep - t) if t < Tdep else 1.0
    for l in range(5):
        tau = par[1 + l] + par[6 + l] * nu[1 + l]
        if tau < 1.0: tau = 1.0
        pout[1 + l] = 1.0 / tau
    pout[6] = 0.0

@njit(cache=True)
def phif(t, nu, eta, par, ipar):
    T = ipar[0]
    s = 0.0
    for l in range(5): s += nu[1 + l]
    if t < T: return s
    return par[11] * (s + nu[0])

@njit(cache=True)
def draweta(t, N, par, ipar, out):
    out[0] = 0.0

class Braess(TwoBranchModel):
    def __init__(self, toll=0.0, T=150, Tdep=40, a=(2., 12., 12., 2., 1.), b=(30., 0., 0., 30., 0.), P=50.0, temp=1.0):
        self.n, self.T, self.pdim = 7, T, 0
        self.m0 = np.zeros(7); self.m0[0] = 1.0
        self.toll = np.array([0, 0, 0, 0, toll], float); self.temp = temp
        self.par = np.array([Tdep, *a, *b, P], float); self.ipar = np.array([T], np.int64)
        self.envp, self.phif, self.draweta = envp, phif, draweta
        self.B = [sp.identity(7, format='csr') for _ in range(T)]
        self.pi = None
    def cnaive(self, t, nu, eta):
        c = np.zeros(7); c[1:6] = 1.0 if t < self.T else self.par[11]
        if t == self.T: c[0] = self.par[11]
        return c
    def build_A(self, pi):
        """pi[t][v] = probabilities over OUT[v] for a choice made at time t at node v."""
        A = []
        for t in range(self.T):
            rows, cols, vals = [], [], []
            for v, links in OUT.items():
                pr = pi[t][v]
                src = [0] if v == 0 else [1 + l for l in range(5) if HEAD[l] == v]
                for s_ in src:
                    for l, q in zip(links, pr):
                        rows.append(s_); cols.append(1 + l); vals.append(q)
            for l in range(5):
                if HEAD[l] == 3: rows.append(1 + l); cols.append(6); vals.append(1.0)
            rows.append(6); cols.append(6); vals.append(1.0)
            A.append(sp.csr_matrix((vals, (rows, cols)), shape=(7, 7)))
        return A
    def uniform_policy(self):
        return [{v: np.ones(len(l)) / len(l) for v, l in OUT.items()} for _ in range(self.T)]
    def best_response(self, P):
        """Soft-min backward induction given event probabilities P (T x n). Returns logit policy."""
        T = self.T; Pen = self.par[11]; tmp = self.temp
        V = np.zeros((T + 1, 7)); V[T, :6] = Pen
        pi = [None] * T
        for t in range(T - 1, -1, -1):
            pi[t] = {}; S = {}
            for v, links in OUT.items():
                C = np.array([self.toll[l] + V[t + 1, 1 + l] for l in links])
                z = -C / tmp; z -= z.max(); w = np.exp(z); w /= w.sum()
                pi[t][v] = w
                S[v] = -tmp * np.log(np.sum(np.exp(-(C - C.min()) / tmp))) + C.min()
            S[3] = 0.0
            for l in range(5):
                q = P[t, 1 + l]
                V[t, 1 + l] = 1.0 + q * S[HEAD[l]] + (1 - q) * V[t + 1, 1 + l]
            d = P[t, 0]
            V[t, 0] = d * S[0] + (1 - d) * V[t + 1, 0]
        return pi, V
    def solve_mfe(self, damp=0.5, tol=1e-12, maxit=20000, iters=None, verbose=False, init=None):
        """Damped fixed-point iteration on the flow with adaptive step (halved whenever the
        fixed-point residual increases). iters: stop after this many iterations (approximate MFE)."""
        return solve_fixed_point(self, damp, tol, maxit, iters, init)

def solve_fixed_point(model, damp=0.5, tol=1e-12, maxit=20000, iters=None, init=None):
    T = model.T
    if init is None:
        model.A = model.build_A(model.uniform_policy())
        m, P = forward(model)
    else:
        m = init.copy(); P = np.array([model.p(t, m[t], model.eta_mean(t)) for t in range(T)])
    hist = []; best = np.inf; a = damp
    nit = maxit if iters is None else iters
    for it in range(nit):
        pi, V = model.best_response(P)
        model.A = model.build_A(pi)
        m_new, _ = forward(model, pref=P)
        err = np.abs(m_new - m).max(); hist.append(err)
        if err > best * 1.0000001: a = max(a * 0.5, 1e-4)
        best = min(best, err)
        if iters is None and err < tol: break
        m = (1 - a) * m + a * m_new
        P = np.array([model.p(t, m[t], model.eta_mean(t)) for t in range(T)])
    pi, V = model.best_response(np.array([model.p(t, m[t], model.eta_mean(t)) for t in range(T)]))
    model.pi = pi; model.V = V; model.A = model.build_A(pi); model.fp_hist = hist
    return hist
