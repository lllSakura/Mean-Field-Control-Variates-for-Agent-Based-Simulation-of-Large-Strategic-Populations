
"""Dynamic network routing mean-field game (multi-destination).
Agent state: waiting at origin for an (o,d) pair, travelling on link l with destination d, or arrived.
On link l an agent exits in a period with probability 1/tau_l, tau_l = fft_l * (1 + alpha*(rho_l/kappa_l)^beta) + lin_l*rho_l,
rho_l = population fraction on l (all destinations). At the head node it chooses the next link by a logit
(entropy-regularised) best response to tolls plus continuation values; at its destination it arrives.
Departures are exogenous: uniform over [0, Tdep). Social cost = total time spent on links + penalty P per agent not arrived at T."""
import numpy as np, scipy.sparse as sp
from numba import njit
from .core import TwoBranchModel, forward

@njit(cache=True)
def envp(t, nu, eta, par, ipar, pout):
    # ipar: [T, nL, nD, nW]; par: [Tdep, P, alpha, beta, fft(nL), kappa(nL), lin(nL)]
    nL = ipar[1]; nD = ipar[2]; nW = ipar[3]
    Tdep = par[0]; alpha = par[2]; beta = par[3]
    for l in range(nL):
        rho = 0.0
        for d in range(nD): rho += nu[d * nL + l]
        tau = par[4 + l] * (1.0 + alpha * (rho / par[4 + nL + l]) ** beta) + par[4 + 2 * nL + l] * rho
        if tau < 1.0: tau = 1.0
        q = 1.0 / tau
        for d in range(nD): pout[d * nL + l] = q
    dep = 1.0 / (Tdep - t) if t < Tdep else 1.0
    for w in range(nW): pout[nD * nL + w] = dep
    pout[nD * nL + nW] = 0.0

@njit(cache=True)
def phif(t, nu, eta, par, ipar):
    T = ipar[0]; nL = ipar[1]; nD = ipar[2]; nW = ipar[3]
    s = 0.0
    for x in range(nD * nL): s += nu[x]
    if t < T: return s
    for w in range(nW): s += nu[nD * nL + w]
    return par[1] * s

@njit(cache=True)
def draweta(t, N, par, ipar, out):
    out[0] = 0.0

class Network(TwoBranchModel):
    def __init__(self, tail, head, fft, kappa, lin, dests, od, T, Tdep, P=50.0, alpha=0.15, beta=4.0, temp=1.0, toll=None):
        """tail/head: node ids per link (0-based); dests: list of destination nodes; od: dict (o,d)->share (sums to 1)."""
        self.tail, self.head = np.asarray(tail), np.asarray(head)
        nL = len(tail); self.nL = nL; self.dests = list(dests); nD = len(dests); self.nD = nD
        self.ods = [k for k in od if od[k] > 0]; nW = len(self.ods); self.nW = nW
        self.n = nD * nL + nW + 1; self.T = T; self.pdim = 0
        self.m0 = np.zeros(self.n)
        for w, k in enumerate(self.ods): self.m0[nD * nL + w] = od[k]
        self.m0 /= self.m0.sum()
        self.par = np.concatenate([[Tdep, P, alpha, beta], fft, kappa, lin]).astype(float)
        self.ipar = np.array([T, nL, nD, nW], np.int64)
        self.envp, self.phif, self.draweta = envp, phif, draweta
        self.toll = np.zeros(nL) if toll is None else np.asarray(toll, float)
        self.temp = temp
        nodes = sorted(set(self.tail) | set(self.head)); self.nodes = nodes
        self.out = {v: [l for l in range(nL) if self.tail[l] == v] for v in nodes}
        self.B = [sp.identity(self.n, format='csr') for _ in range(T)]
        self.ARR = self.n - 1
    def lstate(self, d, l): return d * self.nL + l
    def cnaive(self, t, nu, eta):
        c = np.zeros(self.n); nl = self.nD * self.nL
        if t < self.T: c[:nl] = 1.0
        else: c[:nl + self.nW] = self.par[1]
        return c
    def _pattern(self):
        if hasattr(self, '_pat'): return self._pat
        nL, nD = self.nL, self.nD; rows, cols, srcs = [], [], []
        for d in range(nD):
            dn = self.dests[d]
            for l in range(nL):
                x = self.lstate(d, l); v = self.head[l]
                if v == dn: rows.append(x); cols.append(self.ARR); srcs.append(-1)
                else:
                    for l2 in self.out[v]: rows.append(x); cols.append(self.lstate(d, l2)); srcs.append(d * nL + l2)
        for w, (o, dn) in enumerate(self.ods):
            d = self.dests.index(dn); x = nD * nL + w
            for l2 in self.out[o]: rows.append(x); cols.append(self.lstate(d, l2)); srcs.append(d * nL + l2)
        rows.append(self.ARR); cols.append(self.ARR); srcs.append(-1)
        rows, cols, srcs = map(np.array, (rows, cols, srcs))
        order = np.lexsort((cols, rows)); rows, cols, srcs = rows[order], cols[order], srcs[order]
        indptr = np.searchsorted(rows, np.arange(self.n + 1))
        # links sorted by tail for segment soft-min
        lo = np.argsort(self.tail, kind='stable'); tails = self.tail[lo]
        starts = np.r_[0, np.nonzero(np.diff(tails))[0] + 1]; seg_nodes = tails[starts]
        node_pos = {v: i for i, v in enumerate(seg_nodes)}
        self._pat = dict(indptr=indptr, cols=cols, srcs=srcs, lo=lo, starts=starts, seg_nodes=seg_nodes, node_pos=node_pos,
                         seg_of_link=np.searchsorted(starts, np.argsort(lo), side='right') - 1)
        return self._pat
    def uniform_policy(self):
        deg = np.array([len(self.out[v]) for v in self.tail], float)
        return np.tile(1.0 / deg, (self.T, self.nD, 1))
    def build_A(self, pol):
        pat = self._pattern(); A = []
        for t in range(self.T):
            flat = pol[t].ravel()
            vals = np.where(pat['srcs'] >= 0, flat[np.maximum(pat['srcs'], 0)], 1.0)
            A.append(sp.csr_matrix((vals, pat['cols'], pat['indptr']), shape=(self.n, self.n)))
        return A
    def best_response(self, P):
        pat = self._pattern(); T, nL, nD, tmp, Pen = self.T, self.nL, self.nD, self.temp, self.par[1]
        lo, starts = pat['lo'], pat['starts']; segl = pat['seg_of_link']; npos = pat['node_pos']
        V = np.zeros((T + 1, self.n)); V[T, :self.n - 1] = Pen
        pol = np.zeros((T, nD, nL))
        headpos = np.array([npos.get(v, -1) for v in self.head])
        wd = np.array([self.dests.index(dn) for (o, dn) in self.ods]); wo = np.array([npos[o] for (o, dn) in self.ods])
        nl = nD * nL; W0 = nl
        for t in range(T - 1, -1, -1):
            Cc = self.toll[None, :] + V[t + 1, :nl].reshape(nD, nL)
            Cs = Cc[:, lo]
            cm = np.minimum.reduceat(Cs, starts, axis=1)
            ex = np.exp(-(Cs - np.repeat(cm, np.diff(np.r_[starts, nL]), axis=1)) / tmp)
            Ssum = np.add.reduceat(ex, starts, axis=1)
            S = cm - tmp * np.log(Ssum)                      # nD x nseg
            pol[t] = np.exp(-(Cc - S[:, segl]) / tmp)
            Sh = np.where(headpos[None, :] >= 0, S[:, np.maximum(headpos, 0)], 0.0)
            for d in range(nD):
                Sh[d, self.head == self.dests[d]] = 0.0
            q = P[t, :nl].reshape(nD, nL)
            V[t, :nl] = (1.0 + q * Sh + (1 - q) * V[t + 1, :nl].reshape(nD, nL)).ravel()
            dp = P[t, W0:W0 + self.nW]
            V[t, W0:W0 + self.nW] = dp * S[wd, wo] + (1 - dp) * V[t + 1, W0:W0 + self.nW]
        return pol, V
    def solve_mfe(self, **kw):
        from .braess import solve_fixed_point
        return solve_fixed_point(self, **kw)

def braess(toll=0.0, T=150, Tdep=40, P=50.0, temp=1.0, a=(2., 10., 10., 2., 1.), b=(45., 0, 0, 45., 0)):
    tail = [0, 0, 1, 2, 1]; head = [1, 2, 3, 3, 2]
    return Network(tail, head, np.array(a), np.ones(5), np.array(b), [3], {(0, 3): 1.0}, T, Tdep, P=P, alpha=0.0, beta=1.0, temp=temp,
                   toll=[0, 0, 0, 0, toll])
