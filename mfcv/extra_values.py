"""Compute in-text numbers that are not direct table entries, and the cost table. Writes results/extra_values.json and paper/tab_cost_rows.tex."""
import os, json, pickle, sys
sys.path.insert(0, os.getcwd())
import numpy as np
V = {}
bdes = json.load(open('data/bdes_design_all.json')); sdes = json.load(open('data/sdes_design_all.json'))
JB = {x['theta']: x for x in bdes}; JS = {x['theta']: x for x in sdes}
V['braessJzero'] = f"{JB[0.0]['J_MF']:.2f}"; jb = min(bdes, key=lambda x: x['J_MF'])
V['braessJopt'] = f"{jb['J_MF']:.2f}"; V['braessthetaopt'] = f"{jb['theta']:g}"; V['braessJremoved'] = f"{JB[12.0]['J_MF']:.2f}"
V['sirJzero'] = f"{JS[0.0]['J_MF']:.2f}"; js = min(sdes, key=lambda x: x['J_MF'])
V['sirJopt'] = f"{js['J_MF']:.2f}"; V['sirthetaopt'] = f"{js['theta']:g}"
V['bBraess'] = f"{JB[6.0]['b']:.1f}"
E1 = {}
for tg in ['braess_t6', 'sioux_t0', 'ride_t0', 'sir_t1']:
    if os.path.exists(f'results/e1_{tg}.json'): E1[tg] = json.load(open(f'results/e1_{tg}.json'))
B = E1['braess_t6']; V['naivelimB'] = f"{1 - B['theory']['rho2_naive']:.3f}"
for tg, c in [('braess_t6', 'B'), ('ride_t0', 'R'), ('sir_t1', 'E')]:
    pl = E1[tg]['theory'].get('pred_LR', {})
    for N, v in pl.items(): V[f'predLR{c}N{N}'] = f"{v['VRF']:.3f}"
V['sigmaE'] = format(E1['sir_t1']['theory']['sigma2_F'], ',.0f').replace(',', '{,}')
tM, tY, nconf = [], [], 0
for tg, R in E1.items():
    for N, r in R['N'].items():
        nconf += 1; tM.append(abs(r['mean_M'] / r['se_M'])); tY.append(abs(r['mean_YLR'] / r['se_YLR']))
V['maxtM'] = f'{max(tM):.2f}'; V['maxtY'] = f'{max(tY):.2f}'; V['nconf'] = str(nconf)
bb = JB[6.0]['b']; J = B['theory']['J_MF']; rel = {}
for N, r in B['N'].items():
    est = r['est_mean']['MFM2'] - J; rel[int(N)] = abs(est - bb / int(N)) / (bb / int(N))
V['biasrelerrBhundred'] = f'{100*rel[100]:.1f}\\%'; V['biasrelerrBthousand'] = f'{100*max(v for k, v in rel.items() if k >= 1000):.1f}\\%'
# timing / cost table
TM = json.load(open('results/timing.json'))
names = {'braess_t6': 'Braess', 'sioux_t0': 'Sioux Falls', 'ride_t0': 'Ride-hailing', 'sir_t1': 'Epidemic'}
rows = []; ov = []; ovs = []; tsol = []
for tg in ['braess_t6', 'sioux_t0', 'ride_t0', 'sir_t1']:
    k = f'{tg}_1000'
    if k not in TM or tg not in E1: continue
    t = TM[k]; th = E1[tg]['theory']; r4 = E1[tg]['N'].get('10000')
    o1 = t['mfm'] / t['plain'] - 1; ov.append(o1); ovs.append(t['shadow'] / t['plain'] - 1); tsol.append(th['t_solve'])
    gM = (1 / r4['VRF']['MFM1'][0]) * t['plain'] / t['mfm']; gL = (1 / r4['VRF']['LR_shadow'][0]) * t['plain'] / t['shadow']
    extra = th.get('t_hessian')
    rows.append(f"{names[tg]} & {t['plain']*1e3:.1f} & {t['mfm']*1e3:.1f} & {t['shadow']*1e3:.1f} & {gM:,.0f} & {gL:,.0f} & {th['t_solve']:.0f} & {th['t_adjoint']:.1f}")
V['overheadMoneRange'] = f"{100*min(ov):.0f}--{100*max(ov):.0f}\\%"
V['overheadShadowRange'] = f"{100*min(ovs):.0f}--{100*max(ovs):.0f}\\%"
V['offlineMaxMinutes'] = f"{max(tsol)/60:.0f}"
open('paper/tab_cost_rows.tex', 'w').write(' \\\\\n'.join(rows))
# E2
if os.path.exists('results/e2_braess_t6.json'):
    E2 = json.load(open('results/e2_braess_t6.json'))
    ts = []
    for r in E2:
        for N, v in r['N'].items():
            ts += [abs(v['mean_M'] / v['se_M']), abs(v['mean_Y'] / v['se_Y'])]
    V['maxtEps'] = f'{max(ts):.2f}'
    st = {r['value']: r for r in E2 if r['mode'] == 'stop'}
    V['epsstoptwo'] = f"{st[2.0]['eps_env']:.3f}"; V['epsexample'] = V['epsstoptwo']
    V['vrfLReps'] = f"{st[2.0]['N']['10000']['LR_shadow'][0]:.3f}"; V['vrfMstoptwoNtenk'] = f"{st[2.0]['N']['10000']['MFM1'][0]:.4f}"
    V['vrfLRconv'] = f"{st[30.0]['N']['10000']['LR_shadow'][0]:.3f}"; V['vrfMconv'] = f"{st[30.0]['N']['10000']['MFM1'][0]:.5f}"
    V['vrfMstoponeNtenk'] = f"{st[1.0]['N']['10000']['MFM1'][0]:.3f}"; V['predMstopone'] = f"{st[1.0]['floor_MFM1'] + st[30.0]['N']['10000']['MFM1'][0]:.3f}"
    V['epsstopone'] = f"{st[1.0]['eps_env']:.3f}"; V['vrfLRstoponeNtenk'] = f"{st[1.0]['N']['10000']['LR_shadow'][0]:.3f}"; V['predLRstopone'] = f"{st[1.0]['pred_LR']['10000']:.3f}"
# design
for pref, c in [('bdes', 'B'), ('sdes', 'E')]:
    f = f'results/design_{pref}.json'
    if not os.path.exists(f): continue
    D = json.load(open(f)); mx = 0
    for N, r in D['N'].items():
        mx = max(mx, max(np.array(r['se_cv']) / np.array(r['mean_cv'])))
        sel = r['selection']; ns = sorted(int(k) for k in sel)
        need = lambda key: next((k for k in ns if sel[str(k)][key] >= 0.9), None)
        a, b = need('PGS_plain'), need('PGS_cv')
        V[f'desneed{c}N{N}plain'] = (f'$>{ns[-1]:,}$'.replace(',', '{,}')) if a is None else f'{a:,}'.replace(',', '{,}')
        V[f'desneed{c}N{N}cv'] = (f'$>{ns[-1]:,}$'.replace(',', '{,}')) if b is None else f'{b:,}'.replace(',', '{,}')
    V[f'maxsedesign{c}'] = f'{100*mx:.2f}\\%'; V['_mx_' + c] = float(mx)

V['maxsedesign'] = f"{100*max(V.get('_mx_B', 0), V.get('_mx_E', 0)):.2f}\\%"
# Sioux travel-time ratios along the flow
for tg, key in [('sioux_t0', 'siouxtaumax'), ('siouxbpr_t0', 'siouxbprtaumax')]:
    if os.path.exists(f'data/{tg}.pkl'):
        pk = pickle.load(open(f'data/{tg}.pkl', 'rb')); m = pk['model']; P = pk['P']
        tau = 1.0 / P[:, :m.nL]; fft = m.par[4:4 + m.nL]
        V[key] = f'{(tau / fft[None, :]).max():.2f}'
gains = [1 / E1[tg]['N']['10000']['VRF']['MFM1'][0] for tg in E1]
V['introrange'] = f"factors of {min(gains):,.0f} to {max(gains):,.0f} at $N=10^4$".replace(',', '{,}')
# keep previously recorded values that cannot be recomputed from the shipped files (e.g. data/*.pkl absent)
if os.path.exists('results/extra_values.json'):
    for k, v in json.load(open('results/extra_values.json')).items(): V.setdefault(k, v)
json.dump(V, open('results/extra_values.json', 'w'), indent=1); print(json.dumps(V, indent=0))
