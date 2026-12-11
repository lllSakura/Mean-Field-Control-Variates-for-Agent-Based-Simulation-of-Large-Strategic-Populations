
"""SIR epidemic with strategic contact choice (two risk groups) and a distancing subsidy theta.
State per group g: S_{g,a} (susceptible with contact level c_a), I_g, R_g. Daily infection probability
1 - exp(-c_a * beta * cI * (nu(I_0) + nu(I_1))); recovery probability gamma. Susceptibles choose the next
day's contact level by a logit best response to private costs (distancing loss minus subsidy, plus
expected sickness cost). Social cost = true distancing losses + sickness costs (subsidy is a transfer)."""
import numpy as np, scipy.sparse as sp
from numba import njit
from .core import TwoBranchModel, forward

NA = 3
@njit(cache=True)
def envp(t, nu, eta, par, ipar, pout):
    # par: [beta, cI, gamma, c0, c1, c2, l_00,l_01,l_02, l_10,l_11,l_12, h0, h1]
    beta = par[0]; cI = par[1]; gam = par[2]
    inf = nu[3] + nu[8]
    for g in range(2):
        for a in range(3):
            pout[g * 5 + a] = 1.0 - np.exp(-par[3 + a] * beta * cI * inf)
        pout[g * 5 + 3] = gam
        pout[g * 5 + 4] = 0.0

@njit(cache=True)
def phif(t, nu, eta, par, ipar):
    s = 0.0
    for g in range(2):
        for a in range(3): s += par[6 + 3 * g + a] * nu[g * 5 + a]
        s += par[12 + g] * nu[g * 5 + 3]
    return s

@njit(cache=True)
def draweta(t, N, par, ipar, out):
    out[0] = 0.0

class SIR(TwoBranchModel):
    def __init__(self, theta=0.0, T=150, beta=0.5, cI=0.6, gamma=0.1, c=(0.3, 0.6, 1.0), L=(1.0, 2.0), h=(2.0, 20.0),
                 share=(0.8, 0.2), i0=0.01, temp=0.5):
        self.n, self.T, self.pdim = 10, T, 0
        c = np.array(c); self.c = c
        loss = np.array([[L[g] * (1 - ca) ** 2 for ca in c] for g in range(2)])
        self.loss = loss; self.h = np.array(h); self.theta = theta; self.temp = temp; self.gamma = gamma
        self.par = np.array([beta, cI, gamma, *c, *loss.ravel(), *h], float); self.ipar = np.array([T], np.int64)
        self.m0 = np.zeros(10)
        for g in range(2):
            self.m0[g * 5 + 2] = share[g] * (1 - i0); self.m0[g * 5 + 3] = share[g] * i0
        self.envp, self.phif, self.draweta = envp, phif, draweta
        A = sp.lil_matrix((10, 10))
        for g in range(2):
            for a in range(3): A[g * 5 + a, g * 5 + 3] = 1.0
            A[g * 5 + 3, g * 5 + 4] = 1.0; A[g * 5 + 4, g * 5 + 4] = 1.0
        self.A = [A.tocsr() for _ in range(T)]
    def cnaive(self, t, nu, eta):
        cv = np.zeros(10)
        for g in range(2):
            cv[g * 5:g * 5 + 3] = self.loss[g]; cv[g * 5 + 3] = self.h[g]
        return cv
    def uniform_policy(self):
        return np.full((self.T, 2, NA), 1.0 / NA)
    def build_A(self, pol):
        rows, cols, src = [], [], []
        for g in range(2):
            for a in range(3):
                for a2 in range(3): rows.append(g * 5 + a); cols.append(g * 5 + a2); src.append(g * 3 + a2)
            rows += [g * 5 + 3, g * 5 + 4]; cols += [g * 5 + 3, g * 5 + 4]; src += [-1, -1]
        rows, cols, src = map(np.array, (rows, cols, src))
        self.B = []
        for t in range(self.T):
            flat = pol[t].ravel(); vals = np.where(src >= 0, flat[np.maximum(src, 0)], 1.0)
            self.B.append(sp.csr_matrix((vals, (rows, cols)), shape=(10, 10)))
        return self.A
    def best_response(self, P):
        T, tmp = self.T, self.temp
        V = np.zeros((T + 1, 10)); pol = np.zeros((T, 2, NA))
        priv = self.loss - self.theta * (1 - self.c)[None, :]
        for t in range(T - 1, -1, -1):
            for g in range(2):
                Vn = V[t + 1, g * 5:g * 5 + 3]; cm = Vn.min(); z = np.exp(-(Vn - cm) / tmp)
                pol[t, g] = z / z.sum(); W = cm - tmp * np.log(z.sum())
                VI = V[t + 1, g * 5 + 3]
                for a in range(3):
                    p = P[t, g * 5 + a]
                    V[t, g * 5 + a] = priv[g, a] + p * VI + (1 - p) * W
                V[t, g * 5 + 3] = self.h[g] + (1 - self.gamma) * V[t + 1, g * 5 + 3]
        return pol, V
