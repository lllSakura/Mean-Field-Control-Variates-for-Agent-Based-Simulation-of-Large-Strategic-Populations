
"""Ride-hailing driver repositioning on a 3x3 zone grid with Poisson demand (exogenous aggregate input).
Driver states: idle(z), trip(z,z'), reloc(z). An idle driver in zone z is matched with probability
1 - exp(-eta_z / nu(idle z)) (urn-ball matching), eta_z = D_z / N with D_z ~ Poisson(N lambda_z(t)).
A matched driver starts a trip to z' ~ OD_t(z, .) lasting a geometric time with mean 1 + dist(z,z').
An unmatched driver stays or relocates to an adjacent zone by a logit best response to expected earnings,
relocation cost and a platform subsidy theta for relocations into the peripheral zones.
Platform cost per period = value of lost requests (expected given state and demand) + subsidies paid."""
import numpy as np, scipy.sparse as sp
from numba import njit
from .core import TwoBranchModel, forward

Z = 9
XY = [(i // 3, i % 3) for i in range(Z)]
DIST = np.array([[abs(a[0] - b[0]) + abs(a[1] - b[1]) for b in XY] for a in XY], float)
NB = [[z] + [w for w in range(Z) if DIST[z, w] == 1] for z in range(Z)]
PERIPH = np.array([1.0 if z != 4 else 0.0 for z in range(Z)])
# state index: idle z -> z ; trip (z,z') -> 9 + 9z + z' ; reloc z -> 90 + z
NS = 99

@njit(cache=True)
def envp(t, nu, eta, par, ipar, pout):
    # par: [vlost, theta, qtrip(81)]
    for z in range(9):
        idle = nu[z]
        if idle > 1e-12:
            pout[z] = 1.0 - np.exp(-eta[z] / idle)
        else:
            pout[z] = 1.0
    for k in range(81): pout[9 + k] = par[2 + k]
    for z in range(9): pout[90 + z] = 1.0

@njit(cache=True)
def phif(t, nu, eta, par, ipar):
    T = ipar[0]
    if t >= T: return 0.0
    s = 0.0
    for z in range(9):
        idle = nu[z]
        served = idle * (1.0 - np.exp(-eta[z] / idle)) if idle > 1e-12 else 0.0
        s += par[0] * (eta[z] - served)
    # subsidies paid for relocations that are under way (state reloc z, peripheral z), booked at arrival
    for z in range(9):
        if z != 4: s += par[1] * nu[90 + z]
    return s

@njit(cache=True)
def draweta(t, N, par, ipar, out):
    for z in range(9):
        lam = par[83 + t * 9 + z] * N
        out[z] = np.random.poisson(lam) / N

class Ride(TwoBranchModel):
    def __init__(self, theta=0.0, T=96, base=0.012, peak=0.03, comm=0.25, fare0=1.0, fare1=0.6, cmove=0.15, vlost=1.0, temp=0.15):
        self.n, self.T, self.pdim = NS, T, 9
        tt = np.arange(T)
        prof = np.exp(-0.5 * ((tt - 0.3 * T) / (0.1 * T)) ** 2)    # morning peak
        lam = np.zeros((T, Z)); OD = np.zeros((T, Z, Z))
        for t in range(T):
            for z in range(Z):
                periph = PERIPH[z]
                lam[t, z] = base * (1.5 if z == 4 else 1.0) + peak * prof[t] * periph
                w = np.ones(Z); w[4] += 4.0 * prof[t] * periph + 1.0
                w[z] *= 0.3; OD[t, z] = w / w.sum()
        self.lam, self.OD = lam, OD
        self.qtrip = np.array([1.0 / (1.0 + DIST[z, w]) for z in range(Z) for w in range(Z)])
        self.theta, self.comm, self.cmove, self.temp = theta, comm, cmove, temp
        self.fare = fare0 + fare1 * DIST
        self.par = np.concatenate([[vlost, theta], self.qtrip, lam.ravel()]).astype(float)
        self.ipar = np.array([T], np.int64)
        self.m0 = np.zeros(NS); self.m0[:Z] = 1.0 / Z
        self.envp, self.phif, self.draweta = envp, phif, draweta
        A = []
        for t in range(T):
            At = sp.lil_matrix((NS, NS))
            for z in range(Z):
                for w in range(Z): At[z, 9 + 9 * z + w] = OD[t, z, w]
                At[90 + z, z] = 1.0
                for w in range(Z): At[9 + 9 * z + w, w] = 1.0
            A.append(At.tocsr())
        self.A = A
    def eta_mean(self, t): return self.lam[min(t, self.T - 1)].copy()
    def eta_cov(self, t): return np.diag(self.lam[min(t, self.T - 1)])
    def cnaive(self, t, nu, eta):
        # per-agent cost holding the environment fixed: lost-demand term is not per-agent separable; use subsidy part
        # plus the linear served term -vlost * p(z) for idle drivers (per-driver expected service)
        c = np.zeros(NS)
        if t >= self.T: return c
        p = self.p(t, nu, eta)
        c[:Z] = -self.par[0] * p[:Z]
        for z in range(Z):
            if z != 4: c[90 + z] = self.theta
        return c
    def uniform_policy(self):
        pol = np.zeros((self.T, Z, 5))
        for z in range(Z): pol[:, z, :len(NB[z])] = 1.0 / len(NB[z])
        return pol
    def build_A(self, pol):
        rows, cols, src = [], [], []
        for z in range(Z):
            for k, w in enumerate(NB[z]):
                rows.append(z); cols.append(z if k == 0 else 90 + w); src.append(z * 5 + k)
            for w in range(Z): rows.append(9 + 9 * z + w); cols.append(9 + 9 * z + w); src.append(-1)
            rows.append(90 + z); cols.append(90 + z); src.append(-1)
        rows, cols, src = map(np.array, (rows, cols, src))
        self.B = []
        for t in range(self.T):
            flat = pol[t].ravel(); vals = np.where(src >= 0, flat[np.maximum(src, 0)], 1.0)
            self.B.append(sp.csr_matrix((vals, (rows, cols)), shape=(NS, NS)))
        return self.A
    def best_response(self, P):
        T, tmp = self.T, self.temp
        V = np.zeros((T + 1, NS)); pol = np.zeros((T, Z, 5))
        earn = -(1 - self.comm) * self.fare
        for t in range(T - 1, -1, -1):
            Vn = V[t + 1]
            for z in range(Z):
                for w in range(Z):
                    q = self.qtrip[9 * z + w]
                    V[t, 9 + 9 * z + w] = q * Vn[w] + (1 - q) * Vn[9 + 9 * z + w]
                V[t, 90 + z] = Vn[z]
            for z in range(Z):
                opts = np.array([Vn[z]] + [self.cmove - self.theta * PERIPH[w] + Vn[90 + w] for w in NB[z][1:]])
                cm = opts.min(); e = np.exp(-(opts - cm) / tmp); pr = e / e.sum()
                pol[t, z, :len(opts)] = pr; Wz = cm - tmp * np.log(e.sum())
                p = P[t, z]
                matched = np.sum(self.OD[t, z] * (earn[z] + Vn[9 + 9 * z:9 + 9 * z + 9]))
                V[t, z] = p * matched + (1 - p) * Wz
        return pol, V
