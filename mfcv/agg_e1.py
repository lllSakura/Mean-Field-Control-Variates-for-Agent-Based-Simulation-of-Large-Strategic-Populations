"""Aggregate E1 replications: variance-reduction factors of all estimators versus N.
usage: python mfcv/agg_e1.py <tag> <N1,N2,...> [mfm2=1]"""
import sys, os, json, glob, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import analysis as AN

def load(tag, N, keys):
    fs = sorted(glob.glob(f'raw/{tag}/N{N}_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0]))
    out = {k: [] for k in keys}; walls = []
    for f in fs:
        d = np.load(f)
        for k in keys:
            if k in d.files: out[k].append(d[k])
        walls.append(float(d['wall']) / len(d['F']))
    out = {k: np.concatenate(v) for k, v in out.items() if v}
    out['wall_per_rep'] = float(np.mean(walls))
    return out

def main():
    tag = sys.argv[1]; Ns = [int(x) for x in sys.argv[2].split(',')]
    do2 = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    pk = pickle.load(open(f'data/{tag}.pkl', 'rb'))
    model, m, P, adj, lin = pk['model'], pk['mref'], pk['P'], pk['adj'], pk['lin']
    th = json.load(open(f'data/{tag}_theory.json'))
    H = None
    if do2 and model.pdim == 0 and model.n <= 20:
        t0 = time.time(); H = AN.hessians(model, m, P, lin, adj); th['t_hessian'] = time.time() - t0
    res = dict(tag=tag, theory=th, N={})
    for N in Ns:
        d = load(tag, N, ['F', 'Y', 'Pt', 'M', 'D', 'CR', 'CS', 'ET'])
        F = d['F']; R = len(F); r = {}
        r['R'] = R; r['meanF'] = float(F.mean()); r['seF'] = float(F.std(ddof=1) / np.sqrt(R)); r['NvarF'] = float(N * F.var(ddof=1))
        r['bias_MF'] = float(F.mean() - th['J_MF'])
        est = {}
        est['naive_shadow'] = AN.crossfit(F, d['Y'][:, 1])
        est['timedisagg_shadow'] = AN.crossfit(F, d['Pt'])
        est['LR_shadow'] = F - d['Y'][:, 0]
        est['LR_shadow_fit'] = AN.crossfit(F, d['Y'][:, 0])
        est['MFM1'] = F - d['M']
        est['MFM1_fit'] = AN.crossfit(F, d['M'])
        if 'CS' in d:
            X0 = d['CS'][:, 0, :].astype(float) - N * model.m0[None, :]   # centred at the known mean
            keep = X0.std(0) > 0
            if keep.any(): est['initial_CV'] = AN.crossfit(F, X0[:, keep][:, :-1] if keep.sum() > 1 else X0[:, keep])
        if 'ET' in d and model.pdim > 0:
            lam = np.array([model.eta_mean(t) for t in range(model.T)])
            Xe = (d['ET'][:, :, :model.pdim] - lam[None]).sum(1)
            est['input_CV'] = AN.crossfit(F, Xe)
        if H is not None and 'CR' in d:
            Q = AN.mfm2_correction(model, m, H, d['CR'], N)
            est['MFM2'] = F - d['M'] - Q
            est['MFM2_fit'] = AN.crossfit(F, d['M'] + Q)
            r['mean_MFM2_ctrl'] = float((d['M'] + Q).mean()); r['se_MFM2_ctrl'] = float((d['M'] + Q).std(ddof=1) / np.sqrt(R))
        r['mean_M'] = float(d['M'].mean()); r['se_M'] = float(d['M'].std(ddof=1) / np.sqrt(R))
        r['mean_YLR'] = float(d['Y'][:, 0].mean()); r['se_YLR'] = float(d['Y'][:, 0].std(ddof=1) / np.sqrt(R))
        r['VRF'] = {k: AN.vrf(F, z) for k, z in est.items()}
        r['est_mean'] = {k: float(z.mean()) for k, z in est.items()}
        r['est_se'] = {k: float(z.std(ddof=1) / np.sqrt(R)) for k, z in est.items()}
        r['dec_max_mean'] = float(d['D'].max(1).mean()); r['dec_mean'] = float(d['D'].mean())
        r['wall_per_rep'] = d['wall_per_rep']
        res['N'][str(N)] = r
        print(N, R, {k: round(v[0], 5) for k, v in r['VRF'].items()}, flush=True)
    json.dump(res, open(f'results/e1_{tag}.json', 'w'), indent=1)

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True); main()
