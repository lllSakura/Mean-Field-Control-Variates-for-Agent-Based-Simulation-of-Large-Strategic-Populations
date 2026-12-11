"""Aggregate E2 (reference-error) and E3 (design / selection) experiments.
usage: python mfcv/agg_e2_design.py e2 <base_tag>
       python mfcv/agg_e2_design.py design <prefix> <thetas comma> <Ns comma> <design_json>"""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import analysis as AN

def load(tag, N, keys=('F', 'Y', 'M')):
    fs = sorted(glob.glob(f'raw/{tag}/N{N}_*.npz'), key=lambda s: int(s.split('_')[-1].split('.')[0]))
    out = {k: [] for k in keys}; walls = []
    for f in fs:
        d = np.load(f)
        for k in keys:
            if k in d.files: out[k].append(d[k])
        walls.append(float(d['wall']) / len(d['F']))
    o = {k: np.concatenate(v) for k, v in out.items() if v}; o['wall'] = float(np.mean(walls)) if walls else None
    return o

def e2(base):
    res = []
    for mode in ['stop', 'mis']:
        recs = json.load(open(f'data/{base}_eps_{mode}.json'))
        for rec in recs:
            r = dict(rec); r['N'] = {}
            for N in [1000, 10000]:
                d = load(rec['tag'], N)
                if 'F' not in d: continue
                F = d['F']
                r['N'][str(N)] = dict(R=len(F), LR_shadow=AN.vrf(F, F - d['Y'][:, 0]), MFM1=AN.vrf(F, F - d['M']),
                                      naive=AN.vrf(F, AN.crossfit(F, d['Y'][:, 1])), mean_M=float(d['M'].mean()), se_M=float(d['M'].std(ddof=1) / np.sqrt(len(F))),
                                      mean_Y=float(d['Y'][:, 0].mean()), se_Y=float(d['Y'][:, 0].std(ddof=1) / np.sqrt(len(F))))
            res.append(r); print(rec['tag'], {N: (round(v['LR_shadow'][0], 4), round(v['MFM1'][0], 6)) for N, v in r['N'].items()}, flush=True)
    json.dump(res, open(f'results/e2_{base}.json', 'w'), indent=1)

def design(prefix, thetas, Ns, djson):
    des = {round(x['theta'], 6): x for x in json.load(open(djson))}
    rng = np.random.default_rng(12345)
    out = dict(prefix=prefix, thetas=thetas, Ns=Ns, design=[des[round(t, 6)] for t in thetas], N={})
    for N in Ns:
        Fs, Zs = [], []
        for th in thetas:
            d = load(f'{prefix}_{th:g}', N, keys=('F', 'M')); Fs.append(d['F']); Zs.append(d['F'] - d['M'])
        R = min(len(f) for f in Fs); Fs = np.array([f[:R] for f in Fs]); Zs = np.array([z[:R] for z in Zs])
        mu = Zs.mean(1); se = Zs.std(1, ddof=1) / np.sqrt(R)
        JMF = np.array([des[round(t, 6)]['J_MF'] for t in thetas]); b = np.array([des[round(t, 6)]['b'] or 0.0 for t in thetas])
        best = int(np.argmin(mu)); mf = int(np.argmin(JMF)); mfb = int(np.argmin(JMF + b / N))
        vr = [float(np.var(Zs[i], ddof=1) / np.var(Fs[i], ddof=1)) for i in range(len(thetas))]
        rec = dict(R=R, mean_cv=mu.tolist(), se_cv=se.tolist(), mean_plain=Fs.mean(1).tolist(), se_plain=(Fs.std(1, ddof=1) / np.sqrt(R)).tolist(),
                   VRF=vr, best=thetas[best], best_MF=thetas[mf], best_MFb=thetas[mfb],
                   regret_MF=float(mu[mf] - mu[best]), regret_MFb=float(mu[mfb] - mu[best]), bias=(mu - JMF).tolist(), pred_bias=(b / N).tolist())
        # ranking and selection by resampling: equal allocation of n replications per alternative
        gaps = mu - mu[best]; delta = 0.25 * np.sort(gaps)[1] if len(gaps) > 1 else 0.0
        sel = {}
        tol = 1e-3 * mu.min()                     # indifference zone: 0.1% of the best cost
        good = gaps <= tol
        for n in [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]:
            B = 2000; cs_p = cs_c = gs_p = gs_c = 0; rg_p = rg_c = 0.0
            for _ in range(B):
                idx = rng.integers(0, R, (len(thetas), n))
                mp = np.take_along_axis(Fs, idx, 1).mean(1); mc = np.take_along_axis(Zs, idx, 1).mean(1)
                ip, ic = int(np.argmin(mp)), int(np.argmin(mc))
                cs_p += ip == best; cs_c += ic == best; gs_p += good[ip]; gs_c += good[ic]
                rg_p += gaps[ip]; rg_c += gaps[ic]
            sel[str(n)] = dict(PCS_plain=cs_p / B, PCS_cv=cs_c / B, PGS_plain=gs_p / B, PGS_cv=gs_c / B,
                               regret_plain=rg_p / B, regret_cv=rg_c / B)
        rec['tol'] = float(tol)
        rec['selection'] = sel
        out['N'][str(N)] = rec
        print(N, 'best', thetas[best], 'MF', thetas[mf], 'MF+b/N', thetas[mfb], 'regretMF %.4f' % rec['regret_MF'],
              {k: (round(v['PGS_plain'],3), round(v['PGS_cv'],3), '%.4f' % v['regret_plain'], '%.4f' % v['regret_cv']) for k, v in sel.items()}, flush=True)
    json.dump(out, open(f'results/design_{prefix}.json', 'w'), indent=1)

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    if sys.argv[1] == 'e2': e2(sys.argv[2])
    else:
        design(sys.argv[2], [float(x) for x in sys.argv[3].split(',')], [int(x) for x in sys.argv[4].split(',')], sys.argv[5])
