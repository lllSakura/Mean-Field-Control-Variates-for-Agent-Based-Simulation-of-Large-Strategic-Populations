"""Rebuild a TwoBranchModel from exported simulator inputs (data/<tag>.npz) and the testbed module, so that
linearisation, adjoint, innovation covariances and Hessians can be recomputed for the deployed policy without
re-solving the equilibrium. The flow m and event probabilities P along it are recomputed by forward recursion
and checked against the stored reference."""
import importlib
import numpy as np
import scipy.sparse as sp
from .core import TwoBranchModel, forward
from .counts import probs_from_cum

MODULES = {'braess': 'mfcv.network', 'sioux': 'mfcv.network', 'siouxbpr': 'mfcv.network', 'sir': 'mfcv.sir',
           'ride': 'mfcv.ride', 'bdes': 'mfcv.network', 'sdes': 'mfcv.sir', 'siouxtop': 'mfcv.network'}


def module_for(tag):
    return importlib.import_module(MODULES[tag.split('_')[0]])


def unpack(ptr, idx, cum, n):
    pr = probs_from_cum(ptr, idx, cum)
    mats = []
    for t in range(ptr.shape[0]):
        nnz = ptr[t, -1]
        mats.append(sp.csr_matrix((pr[t, :nnz], idx[t, :nnz], ptr[t]), shape=(n, n)))
    return mats


class NpzModel(TwoBranchModel):
    def __init__(self, d, mod):
        self.d = d
        self.n, self.T, self.pdim = int(d['n']), int(d['T']), int(d['pdim'])
        self.m0 = np.asarray(d['m0'], float)
        self.A = unpack(d['Aptr'], d['Aidx'], d['Acum'], self.n)
        self.B = unpack(d['Bptr'], d['Bidx'], d['Bcum'], self.n)
        self.par, self.ipar = np.asarray(d['par'], float), np.asarray(d['ipar'], np.int64)
        self.envp, self.phif, self.draweta = mod.envp, mod.phif, mod.draweta
        self._cnaive = np.asarray(d['cnaive'], float)
        self._etabar = np.asarray(d['etabar'], float)

    def eta_mean(self, t):
        if self.pdim == 0:
            return np.zeros(1)
        return self._etabar[min(t, self.T - 1)].copy()

    def eta_cov(self, t):
        # Poisson counts with mean N*lambda divided by N: N Cov = diag(lambda)
        if self.pdim == 0:
            return np.zeros((1, 1))
        return np.diag(self._etabar[min(t, self.T - 1)])

    def cnaive(self, t, nu, eta):
        return self._cnaive[t]


def load(path_npz, tag):
    d = dict(np.load(path_npz))
    mod = module_for(tag)
    model = NpzModel(d, mod)
    m, P = forward(model)
    err = float(np.abs(m - d['mref']).max())
    return model, d, mod, m, P, err
