"""Generate values.tex and all table bodies of the revised manuscript and online supplement.

Inputs: results/rev/{e1c,eps,design,agent,siouxtop,timing}, results/rev/diag.json, results/rev/multistart.json and the
archived agent-level results (results/archive/e1_*.json, e2_braess_t6.json). Every number quoted in the text is a
macro written here.
usage: python -m mfcv.rev_outputs <rev results dir> <archive dir> <latex dir>"""
import sys, os, json, glob
import numpy as np

TAGS = ['braess_t6', 'sioux_t0', 'ride_t0', 'sir_t1']
LET = dict(braess_t6='B', sioux_t0='S', ride_t0='R', sir_t1='E', siouxbpr_t0='SB')
NAME = dict(braess_t6='Braess', sioux_t0='Sioux Falls', ride_t0='Ride-hailing', sir_t1='Epidemic', siouxbpr_t0='Sioux Falls, BPR')
WORD = {100: 'hundred', 316: 'threehundred', 1000: 'thousand', 3162: 'threethousand', 10000: 'tenk', 100000: 'hundredk'}
V = {}


def put(k, v):
    assert k.isalpha(), k
    V[k] = v


def fnum(x, sig=3):
    """Number with `sig` significant digits, thousands separators, scientific notation outside [1e-3, 1e6)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '---'
    x = float(x)
    if x == 0:
        return '0'
    ax = abs(x)
    if ax < 1e-3 or ax >= 1e6:
        e = int(np.floor(np.log10(ax))); m = x / 10 ** e
        ms = f'{m:.{max(sig - 1, 0)}f}'
        if ms.startswith('10'):
            e += 1; ms = f'{m / 10:.{max(sig - 1, 0)}f}'
        return f'${ms}\\times10^{{{e}}}$'
    d = max(sig - 1 - int(np.floor(np.log10(ax))), 0)
    s = f'{x:,.{d}f}'.replace(',', '{,}')
    if x < 0:
        s = '$-$' + s[1:]
    return s


def fint(x):
    return f'{int(round(x)):,}'.replace(',', '{,}')


def fpct(x, d=1):
    return f'{100 * x:.{d}f}\\%'


def fslope(x):
    return f'${x:.3f}$'.replace('-', '-')


def ci(v, sig=3):
    return f'{fnum(v[0], sig)} [{fnum(v[1], 2)}, {fnum(v[2], 2)}]'


def slope_fit(N, y):
    A = np.vstack([np.log(N), np.ones(len(N))]).T
    return float(np.linalg.lstsq(A, np.log(y), rcond=None)[0][0])


def main():
    rev, arch_dir, tex = sys.argv[1], sys.argv[2], sys.argv[3]
    S = json.load(open(f'{rev}/e1c/summary.json'))
    A = {t: json.load(open(f'{arch_dir}/e1_{t}.json')) for t in TAGS + ['siouxbpr_t0']}
    diag = json.load(open(f'{rev}/diag.json'))
    ms = json.load(open(f'{rev}/multistart.json'))
    EPS = json.load(open(f'{rev}/eps/eps_summary.json'))
    TIM = json.load(open(f'{rev}/timing/timing.json'))
    DB = json.load(open(f'{rev}/design/analysis_bdes.json')); DE = json.load(open(f'{rev}/design/analysis_sdes.json'))
    PB = json.load(open(f'{rev}/design/bdes_prep.json')); PE = json.load(open(f'{rev}/design/sdes_prep.json'))
    ST = json.load(open(f'{rev}/siouxtop/siouxtop_results.json'))
    oldv = json.load(open(f'{arch_dir}/extra_values.json')) if os.path.exists(f'{arch_dir}/extra_values.json') else {}

    def vr(t, N, key):
        return S[t]['N'][str(N)]['VRF'].get(key)

    # ------------------------------------------------------------------ scaling (count simulator)
    gains = {t: 1 / vr(t, 10000, 'MFM1')[0] for t in TAGS}
    put('introgainsrange', f'{fnum(min(gains.values()), 2)} to {fnum(max(gains.values()), 3)}')
    tol = max(abs(S[t]['slopes']['MFM1']['10000']['slope'] + 1) for t in ['braess_t6', 'sioux_t0', 'ride_t0'])
    put('introslopetol', f'{np.ceil(tol * 200) / 200:.3f}')
    fl = {t: S[t]['theory']['set_info']['frozen_k']['limVRF'] for t in TAGS}
    put('introfrozenrange', f'{100 * min(fl.values()):.0f}\\%--{100 * max(fl.values()):.0f}\\%')
    put('frozenrange', V['introfrozenrange'])
    for t in TAGS + ['siouxbpr_t0']:
        L = LET[t].replace('SB', 'SB')
        sl = S[t]['slopes']
        put(f'slopeMone{L}', fslope(sl['MFM1']['10000']['slope']))
        put(f'slopeMoneCI{L}', f"[${sl['MFM1']['10000']['lo']:.3f}$, ${sl['MFM1']['10000']['hi']:.3f}$]")
        if 'M2' in sl and t in ('braess_t6', 'sir_t1'):
            put(f'slopeMtwo{L}', fslope(sl['M2']['10000']['slope']))
        put(f'gainMone{L}Ntenk', fnum(1 / vr(t, 10000, 'MFM1')[0], 3))
        put(f'frozenlim{L}', fnum(fl.get(t, S[t]['theory']['set_info']['frozen_k']['limVRF']), 3))
    put('slopeMoneEthousand', fslope(S['sir_t1']['slopes']['MFM1']['1000']['slope']))
    put('gainMtwoBNtenk', fnum(1 / vr('braess_t6', 10000, 'M2')[0], 2))
    put('betastartol', f"{np.ceil(100 * max(abs(S[t]['N']['10000']['beta_star']['MFM1'][0] - 1) for t in TAGS)) / 100:.2f}")
    put('frozennokR', fnum(S['ride_t0']['theory']['set_info']['frozen']['limVRF'], 3))
    put('inputonlyR', fnum(S['ride_t0']['theory']['set_info']['input']['limVRF'], 3))
    # unbiasedness
    tm = [abs(v) for t in S for N in S[t]['N'] for k, v in S[t]['N'][N]['t_mean'].items() if v is not None]
    put('nconfcount', str(sum(len(S[t]['N']) for t in S))); put('maxtcount', f'{max(tm):.2f}'); put('ntcount', str(len(tm)))
    # agent-level shadow controls (archive)
    for t in TAGS:
        L = LET[t]; th = A[t]['theory']
        put(f'naivelim{L}', fnum(1 - th['rho2_naive'], 3))
        Ns = sorted(int(n) for n in A[t]['N'])
        nv = {N: A[t]['N'][str(N)]['VRF']['naive_shadow'][0] for N in Ns}
        lr = {N: A[t]['N'][str(N)]['VRF']['LR_shadow'][0] for N in Ns}
        put(f'vrfnaive{L}Nhundred', fnum(nv[100], 3)); put(f'vrfnaive{L}largest', fnum(nv[max(Ns)], 3))
        if 100000 in nv:
            put(f'vrfnaive{L}Nhundredk', fnum(nv[100000], 3))
        k = [N for N in Ns if N >= 1000]
        put(f'slopeLR{L}', fslope(slope_fit(np.array(k), np.array([lr[N] for N in k]))))
        put(f'vrfLR{L}Nhundred', fnum(lr[100], 3))
    put('vrfnaiveBNhundredk', fnum(A['braess_t6']['N']['100000']['VRF']['naive_shadow'][0], 3))
    put('decRthousand', fnum(A['ride_t0']['N']['1000']['dec_mean'], 2))
    put('decRthousandpred', fnum(A['ride_t0']['theory']['pred_LR']['1000']['dec_mean'], 2))
    put('vrfLRENhundred', V['vrfLRENhundred'])
    put('vrfMtwoENhundred', fnum(vr('sir_t1', 100, 'M2')[0], 2))
    put('vrfpilotEhundred', fnum(S['sir_t1']['N']['100']['VRF_pilot']['M1+Q'][0], 2))
    put('vrfMoneENhundred', fnum(vr('sir_t1', 100, 'MFM1')[0], 2))
    put('sirnointroNhundred', fnum(diag['sir']['100']['P_no_initial_infection'], 3))
    put('sirminorNhundred', fpct(diag['sir']['100']['P_minor_given_intro'], 0))
    # BPR variant
    sb = S['siouxbpr_t0']; Jb = sb['theory']['J']
    put('bprgapthousand', fnum(sb['N']['1000']['meanF'] - Jb, 3))
    put('bprJNthousand', fnum(sb['N']['1000']['meanF'], 4)); put('bprJ', fnum(Jb, 4))
    put('bprNvarFthousand', fint(sb['N']['1000']['NvarF'])); put('bprsigma', fint(sb['theory']['sigma2']))
    small = [vr('siouxbpr_t0', N, 'MFM1')[0] for N in [100, 316, 1000, 3162, 10000]]
    put('bprremovedthousand', f'{100 * (1 - min(small)):.0f}\\%')
    put('bprbetathousand', fnum(sb['N']['1000']['beta_star']['MFM1'][0], 3))
    put('vrfbprlarge', fnum(vr('siouxbpr_t0', 1000000, 'MFM1')[0], 3))
    k = [100000, 316228, 1000000]
    put('slopebpr', fslope(slope_fit(np.array(k), np.array([vr('siouxbpr_t0', N, 'MFM1')[0] for N in k]))))
    # bias
    rel = [abs(S['braess_t6']['N'][str(N)]['JN_minus_J']['est'] / S['braess_t6']['N'][str(N)]['JN_minus_J']['pred_bN'] - 1)
           for N in [1000, 3162, 10000, 31623, 100000]]
    put('biasrelerrB', f'at most {100 * max(rel):.1f}\\%')
    rb = diag['ride_bias']
    put('rideb', fnum(rb['b'], 4)); put('rideinputshare', f"{100 * rb['b_input'] / rb['b']:.0f}\\%")
    put('ridebiaspred', fnum(rb['b'] / 1000, 3)); put('ridebiasest', fnum(S['ride_t0']['N']['1000']['JN_minus_J']['est'], 3))
    for N in [1000, 10000]:
        x = S['sir_t1']['N'][str(N)]['JN_minus_J']; w = WORD[N]
        put(f'sirbias{w}', fnum(x['est'], 3)); put(f'sirbiaspred{w}', fnum(x['pred_bN'], 3))
    # ------------------------------------------------------------------ eps experiment
    nconf = 0; tmax = 0.0
    for name in EPS:
        for N in EPS[name]['N']:
            for r in EPS[name]['N'][N]:
                if r is None:
                    continue
                nconf += 1; tmax = max(tmax, abs(r['t']))
    put('nepsconf', str(nconf)); put('maxteps', f'{tmax:.2f}')
    for r in EPS['sir']['recs']:
        if r['mode'] == 'mis' and r['value'] == 0.8:
            put('sirmiseightfloor', fnum(r['floor'], 2))
        if r['mode'] == 'misd' and r['value'] == 0.8:
            put('sirmisdeightfloor', fnum(r['floor'], 2))
    fdmax = max(S[t]['theory']['set_info'][k]['limVRF'] for t in TAGS for k in S[t]['theory']['set_info'] if k.startswith('fd'))
    put('fdmaxfloor', fnum(fdmax, 1))
    # ------------------------------------------------------------------ diagnostics
    put('rideminidle', fnum(diag['ride']['100']['min_idle_share_flow'], 3))
    put('rideemptyNthreehundred', fnum(diag['ride']['316']['P_any_empty_idle_zone'], 3))
    sirt = diag['sir_terminal']
    put('sirJbaseterm', fnum(sirt['base']['J'], 6)); put('sirJaltterm', fnum(sirt['terminal']['J'], 6))
    put('sirterminalchange', f"{100 * abs(sirt['terminal']['J'] / sirt['base']['J'] - 1):.2f}\\%")
    devs = [max(ms[k]['max_flow_dev_from_first']) for k in ms if k != 'sioux']
    put('msstarts', str(ms['braess']['K'] - 1)); put('msmaxdiff', fnum(max(devs), 1))
    put('msmaxdiffS', fnum(max(ms['sioux']['max_flow_dev_from_first']), 1) if 'sioux' in ms else '---')
    rows = []
    for N in [100, 316, 1000, 10000]:
        r = diag['ride'][str(N)]; e = diag['sir'].get(str(N))
        cells = [fint(N), fnum(r['P_any_empty_idle_zone'], 3), fnum(r['frac_zone_periods_empty'], 2), fnum(r['mean_P_overmatch_per_zone_period'], 3)]
        if e:
            cells += [fnum(e['P_no_initial_infection'], 3), fnum(e['theory_P_no_intro'], 3),
                      fnum(e['P_minor_given_intro'], 3) if e['P_minor_given_intro'] is not None else '---', fnum(e['VRF_M1'], 3)]
        else:
            cells += ['---'] * 4
        rows.append(' & '.join(cells))
    e = diag['sir']['50']
    rows.insert(0, ' & '.join(['50', '---', '---', '---', fnum(e['P_no_initial_infection'], 3), fnum(e['theory_P_no_intro'], 3),
                               fnum(e['P_minor_given_intro'], 3), fnum(e['VRF_M1'], 3)]))
    open(f'{tex}/tab_diag_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # ------------------------------------------------------------------ testbeds table
    ext = {}
    for t in TAGS + ['siouxbpr_t0']:
        th = S[t]['theory']; ar = A[t]['theory']
        b = th.get('b')
        if t == 'ride_t0':
            b = rb['b']
        resid = ar.get('fp_resid')
        ext[t] = (th['n'], th['T'], th['pdim'], th['J'], th['sigma2'], b, 1 - ar['rho2_naive'], th['set_info']['frozen_k']['limVRF'], resid)
    rows = []
    for t in TAGS + ['siouxbpr_t0']:
        n, T, d, J, s2, b, nl, fr, res = ext[t]
        rows.append(' & '.join([NAME[t] + (' (B)' if t == 'braess_t6' else ' (S)' if t == 'sioux_t0' else ' (R)' if t == 'ride_t0' else ' (E)' if t == 'sir_t1' else ''),
                                str(n), str(T), str(d), fnum(J, 4), fnum(s2, 4), fnum(b, 4) if b is not None else '---', fnum(nl, 3), fnum(fr, 3),
                                fnum(res, 1) if res is not None else '---']))
    open(f'{tex}/tab_testbeds_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    put('siouxshare', '28.2\\%'); put('siouxtopshare', '33.0\\%')
    put('siouxtaumax', oldv.get('siouxtaumax', '---') if isinstance(oldv.get('siouxtaumax'), str) else fnum(oldv.get('siouxtaumax'), 3) if oldv.get('siouxtaumax') else '---')
    put('siouxbprtaumax', oldv.get('siouxbprtaumax', '---') if isinstance(oldv.get('siouxbprtaumax'), str) else fnum(oldv.get('siouxbprtaumax'), 3) if oldv.get('siouxbprtaumax') else '---')
    # ------------------------------------------------------------------ theory table
    rows = []
    for t in TAGS:
        L = LET[t]; th = S[t]['theory']; n4 = S[t]['N']['10000']; sl = S[t]['slopes']
        pr = A[t]['theory'].get('pred_LR')
        lr = A[t]['N']
        def lrcell(N):
            o = lr[str(N)]['VRF']['LR_shadow'][0]
            p = pr[str(N)]['VRF'] if pr and str(N) in pr else None
            return f'{fnum(o, 2)}/{fnum(p, 2) if p is not None else "---"}'
        rows.append(' & '.join([L, fnum(th['sigma2'], 4), fnum(n4['NvarF'], 4), fnum(n4['VRF']['MFM1'][0], 3),
                                f"${sl['MFM1']['10000']['slope']:.3f}$ [${sl['MFM1']['10000']['lo']:.2f}$, ${sl['MFM1']['10000']['hi']:.2f}$]",
                                f"${sl['M2']['10000']['slope']:.2f}$" if t in ('braess_t6', 'sir_t1') else '---',
                                fnum(th['set_info']['frozen_k']['limVRF'], 3), fnum(n4['VRF']['frozen_k'][0], 3), lrcell(1000), lrcell(10000)]))
    open(f'{tex}/tab_theory_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # ------------------------------------------------------------------ cost table
    rows = []; effs = []; oa = []; oc1 = []; oc2 = []; olr = []; spd = {}
    for t in TAGS:
        for N in [1000, 10000, 100000]:
            r = TIM[f'{t}_{N}']
            ap = r['agent_plain']['median'] * 1e3; cp = r['count_plain']['median'] * 1e3
            m1 = r['agent_M1']['ratio_median']; lrr = r['agent_LRshadow']['ratio_median']; c1 = r['count_M1']['ratio_median']
            c2 = r['count_M1M2']['ratio_median'] if 'count_M1M2' in r else None
            eff = (1 / vr(t, N, 'MFM1')[0]) / c1
            oa.append(m1); olr.append(lrr); oc1.append(c1)
            if c2:
                oc2.append(c2)
            if N == 10000:
                effs.append(eff); spd[t] = ap / cp
            if N == 1000:
                continue
            rows.append(' & '.join([LET[t] if N == 10000 else '', fint(N), fnum(ap, 3), f'$\\times${m1:.2f}', f'$\\times${lrr:.2f}', fnum(cp, 2),
                                    f'$\\times${c1:.2f}', f'$\\times${c2:.2f}' if c2 else '---', fnum(eff, 3)]))
    open(f'{tex}/tab_cost_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    put('speedupcountB', fint(spd['braess_t6'])); put('speedupcountS', fint(spd['sioux_t0']))
    put('speedupcountrange', f"{fint(min(spd.values()))} to {fint(max(spd.values()))}")
    put('overheadagentMone', f'{100 * (min(oa) - 1):+.0f}\\% and {100 * (max(oa) - 1):+.0f}\\%'.replace('-', '$-$'))
    put('overheadagentLR', f'{100 * (min(olr) - 1):.0f}\\%--{100 * (max(olr) - 1):.0f}\\%')
    put('overheadcountMone', f'between {100 * (min(oc1) - 1):+.0f}\\% and {100 * (max(oc1) - 1):+.0f}\\%'.replace('-', '$-$'))
    put('overheadcountMtwo', f'{100 * (min(oc2) - 1):.0f}\\%--{100 * (max(oc2) - 1):.0f}\\%')
    put('effcountrange', f'{fnum(min(effs), 2)} to {fnum(max(effs), 3)}')
    tadj = [S[t]['theory']['t_linearize_adjoint'] for t in TAGS]
    thes = [S[t]['theory']['t_hessian'] for t in ['braess_t6', 'sir_t1']] + [rb['t_hessian']]
    tsol = [A[t]['theory']['t_solve'] for t in TAGS if A[t]['theory'].get('t_solve')] + [p['t_solve'] for p in PB]
    put('offlineadjrange', f'{min(tadj):.2f}--{max(tadj):.2f}\\,s')
    put('offlinehessrange', f'{min(thes):.2f}--{max(thes):.0f}\\,s')
    put('offlinesolverange', f'{min(tsol):.1f}\\,s to {max(tsol) / 60:.0f}\\,min')
    mach = TIM['_machine']
    put('machine', f"one core of an Intel Xeon processor at 2.1\\,GHz (Python {mach['python']}, Numba {mach['numba']}, NumPy {mach['numpy']})")
    # ------------------------------------------------------------------ design
    def dsum(D, P, prefix):
        out = {}
        for N in sorted(D, key=int):
            x = D[N]
            out[int(N)] = x
        return out
    DBs = dsum(DB, PB, 'B'); DEs = dsum(DE, PE, 'E')
    put('refseB', f"{100 * max(max(np.array(x['se']) / np.array(x['mu'])) for x in DBs.values()):.2f}\\%")
    put('refseE', f"{100 * max(max(np.array(x['se']) / np.array(x['mu'])) for x in DEs.values()):.2f}\\%")
    put('desBbesttwenty', f"{DBs[20]['best']:g}")
    put('desBregrettwenty', fnum(DBs[20]['regret_mf'][0], 2)); put('desBregrethundred', fnum(DBs[100]['regret_mf'][0], 2))
    put('desEregrethundred', fnum(DEs[100]['regret_mf'][0], 2))
    put('desEregretpcthundred', f"{100 * DEs[100]['regret_mf'][0] / min(DEs[100]['mu']):.0f}\\%")
    put('desEregretthousand', fnum(DEs[1000]['regret_mf'][0], 2))
    put('desEregretpctthousand', f"{100 * DEs[1000]['regret_mf'][0] / min(DEs[1000]['mu']):.2f}\\%")

    def need(x, k, crn=False):
        v = (x.get('need_crn') or {}).get(k) if crn else x['need'].get(k)
        return '$>$1{,}024' if v is None else fint(v)
    for L, Ds in [('B', DBs), ('E', DEs)]:
        for N, x in Ds.items():
            w = {20: 'twenty', 50: 'fifty', 100: 'hundred', 200: 'twohundred', 500: 'fivehundred', 1000: 'thousand'}[N]
            for k, kk in [('plain', 'plain'), ('M1', 'Mone'), ('M2', 'Mtwo')]:
                put(f'desneed{L}{kk}{w}', need(x, k))
                if x.get('need_crn') and k in x['need_crn']:
                    put(f'desneed{L}crn{kk}{w}', need(x, k, True))
            for k, kk in [('plain', 'plain'), ('M1', 'Mone'), ('M2', 'Mtwo'), ('plain_crn', 'crnplain'), ('M1_crn', 'crnMone')]:
                if x.get('kn') and k in x['kn']:
                    r = x['kn'][k]
                    put(f'kn{L}{kk}{w}', fint(r['mean_total']))
                    put(f'kn{L}{kk}PGS{w}', f"{r['PGS']:.3f}")
                    put(f'kn{L}{kk}cap{w}', f"{100 * r['capped']:.0f}\\%")
    put('desneedBcvthousand', V['desneedBMonethousand'])

    def gs(x):
        s = x['sets']['0.001']; g = [f'{v:g}' for v in s['good']]; a = [f'{v:g}' for v in s['ambiguous']]
        return '\\{' + ', '.join(g) + '\\}' + (' (' + ', '.join(a) + ')' if a else '')
    rows = []
    for L, Ds in [('B', DBs), ('E', DEs)]:
        for i, (N, x) in enumerate(Ds.items()):
            kn = x.get('kn') or {}
            def kc(k):
                if k not in kn:
                    return '---'
                r = kn[k]; s = fint(r['mean_total'])
                if r['capped'] > 0.005:
                    s += f"$^{{c}}$"
                if r['PGS'] < 0.9:
                    s += f"$^{{p}}$"
                return s
            rows.append(' & '.join([('Braess' if L == 'B' else 'Epidemic') if i == 0 else '', fint(N), gs(x), f"{x['mf']:g}",
                                    fnum(x['regret_mf'][0], 2) if x['regret_mf'][0] > 0 else '0',
                                    need(x, 'plain'), need(x, 'M1'), need(x, 'M2'), kc('plain'), kc('M1'), kc('M2')]))
    open(f'{tex}/tab_design_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # CRN rows
    rows = []
    for L, Ds in [('B', DBs), ('E', DEs)]:
        for N, x in Ds.items():
            if not x.get('need_crn'):
                continue
            kn = x.get('kn') or {}
            rows.append(' & '.join([('Braess' if L == 'B' else 'Epidemic'), fint(N), need(x, 'plain', True), need(x, 'M1', True),
                                    fint(kn['plain_crn']['mean_total']) if 'plain_crn' in kn else '---',
                                    fint(kn['M1_crn']['mean_total']) if 'M1_crn' in kn else '---']))
    open(f'{tex}/tab_crn_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # Wilson table: PGS at selected n
    rows = []
    for L, Ds in [('B', DBs), ('E', DEs)]:
        for N, x in Ds.items():
            for n in ['2', '16', '128', '1024']:
                if n not in x['ea']:
                    continue
                cells = [('B' if L == 'B' else 'E'), fint(N), n]
                for k in ['plain', 'M1', 'M2']:
                    r = x['ea'][n][k]
                    cells.append(f"{r['PGS']:.3f} [{r['PGS_ci'][0]:.3f}, {r['PGS_ci'][1]:.3f}]")
                rows.append(' & '.join(cells))
    open(f'{tex}/tab_wilson_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    mfJ = {p['theta']: p['J_MF'] for p in PB}
    put('braessJzero', fnum(mfJ[0.0], 4)); put('braessJopt', fnum(min(mfJ.values()), 4)); put('braessJremoved', fnum(mfJ[12.0], 4))
    put('braessJfive', fnum(mfJ[5.0], 5)); put('braessJsix', fnum(mfJ[6.0], 5)); put('sirJthreefive', fnum(mfE[3.5], 4)) if False else None
    mfE = {p['theta']: p['J_MF'] for p in PE}
    put('sirJzero', fnum(mfE[0.0], 4)); put('sirJopt', fnum(min(mfE.values()), 4)); put('sirJoptarg', f'{min(mfE, key=mfE.get):g}')
    put('sirMoneranged', f"{min(1 / diag['sir'][k]['VRF_M1'] for k in ['50', '100', '316', '1000']):.1f} to {max(1 / diag['sir'][k]['VRF_M1'] for k in ['50', '100', '316', '1000']):.1f}")
    # ------------------------------------------------------------------ EC tables: full scaling tables
    wc = []; wa = []
    def rw(v):
        return (v[2] - v[1]) / 2 / v[0]
    for t in TAGS + ['siouxbpr_t0']:
        rows = []
        for N in sorted(int(n) for n in S[t]['N']):
            x = S[t]['N'][str(N)]; a = A[t]['N'].get(str(N))
            wc += [rw(x['VRF']['MFM1']), rw(x['VRF']['frozen_k'])] + ([rw(x['VRF']['M2'])] if 'M2' in x['VRF'] else [])
            cells = [fint(N), fnum(x['NvarF'], 4), fnum(x['VRF']['MFM1'][0], 3), fnum(x['VRF']['M2'][0], 3) if 'M2' in x['VRF'] else '---',
                     fnum(x['VRF']['frozen_k'][0], 3), fnum(x['N_beta'] if 'N_beta' in x else x['beta_star']['MFM1'][0], 3)]
            if a:
                wa += [rw(a['VRF']['MFM1']), rw(a['VRF']['LR_shadow']), rw(a['VRF']['naive_shadow'])]
                cells += [fint(a['R']), fnum(a['NvarF'], 4), fnum(a['VRF']['MFM1'][0], 3), fnum(a['VRF']['LR_shadow'][0], 3), fnum(a['VRF']['naive_shadow'][0], 3)]
            else:
                cells += ['---'] * 5
            rows.append(' & '.join(cells))
        open(f'{tex}/tab_full_{LET[t]}.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    put('ciwidthcount', f'{100 * max(wc):.0f}\\%'); put('ciwidthagent', f'{100 * max(wa):.0f}\\%')
    ov = []; zs = []
    for t in TAGS + ['siouxbpr_t0']:
        for N in A[t]['N']:
            c = S[t]['N'][N]['VRF']['MFM1']; a = A[t]['N'][N]['VRF']['MFM1']
            ov.append(not (c[2] < a[1] or a[2] < c[1]))
            zs.append(abs(np.log(a[0] / c[0])) / np.hypot(np.log(a[2] / a[1]) / 3.92, np.log(c[2] / c[1]) / 3.92))
    put('agreeMone', f'{sum(ov)} of {len(ov)}'); put('agreeMonezmax', f'{max(zs):.1f}')
    # bias table
    rows = []
    for t in ['braess_t6', 'ride_t0', 'sir_t1', 'sioux_t0', 'siouxbpr_t0']:
        b = S[t]['theory'].get('b') if t != 'ride_t0' else rb['b']
        for N in [100, 1000, 10000, 100000]:
            x = S[t]['N'][str(N)]['JN_minus_J']
            rows.append(' & '.join([LET[t] if N == 100 else '', fint(N), fnum(x['est'], 3), fnum(x['se'], 2),
                                    x['estimator'].replace('MFM1', '$M^{(1)}$').replace('M2', '$M^{(1)},M^{(2)}$'),
                                    fnum(b / N, 3) if b is not None else '---']))
    open(f'{tex}/tab_bias_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # finite-difference table
    rows = []
    for t in TAGS:
        si = S[t]['theory']['set_info']
        rows.append(' & '.join([LET[t]] + [fnum(si[k]['limVRF'], 2) for k in ['fd0.001', 'fd0.0001', 'fd1e-05', 'fd1e-07', 'fd1e-08']]))
    open(f'{tex}/tab_fd_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # Sioux top-4 and BPR agent rows
    info = ST['info']
    tj = f'{rev}/siouxtop/e1c/siouxtop_t0_theory.json'
    if os.path.exists(tj):                       # reproducible rerun with rev_e1 (R = 10,000 per N)
        th = json.load(open(tj)); ST = dict(info=dict(J=th['J'], sigma2=th['sigma2']), frozen_lim=th['set_info']['frozen_k']['limVRF'], N={})
        for N in ['1000', '10000', '100000']:
            z = np.load(f'{rev}/siouxtop/e1c/siouxtop_t0_N{N}.npz'); F = z['F']; MC = z['MC']
            ST['N'][N] = dict(VRF_M1=float(np.var(F - MC[:, 0, :].sum(1)) / np.var(F)), VRF_frozen=float(np.var(F - MC[:, 2, :].sum(1)) / np.var(F)),
                              NvarF=float(int(N) * np.var(F, ddof=1)), JN=float(F.mean()), R=len(F))
        info = ST['info']
    put('stJ', fnum(info['J'], 4)); put('stsigma', fnum(info['sigma2'], 4)); put('stfrozenlim', fnum(ST['frozen_lim'], 3))
    rows = []
    for N in ['1000', '10000', '100000']:
        x = ST['N'][N]; y = S['sioux_t0']['N'][N]
        rows.append(' & '.join([fint(int(N)), fnum(y['VRF']['MFM1'][0], 3), fnum(x['VRF_M1'], 3), fnum(y['VRF']['frozen_k'][0], 3), fnum(x['VRF_frozen'], 3),
                                fnum(y['NvarF'], 4), fnum(x['NvarF'], 4)]))
    open(f'{tex}/tab_siouxtop_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    put('stslope', fslope(slope_fit(np.array([1e3, 1e4, 1e5]), np.array([ST['N'][n]['VRF_M1'] for n in ['1000', '10000', '100000']]))))
    # agent reruns: BPR and Braess
    rows = []
    for p in sorted(glob.glob(f'{rev}/agent/*_agent_N*.npz'), key=lambda s: (s.split('/')[-1].split('_agent')[0], int(s.split('_N')[-1][:-4]))):
        tag = p.split('/')[-1].split('_agent')[0]; N = int(p.split('_N')[-1][:-4])
        z = np.load(p); F, Y, M = z['F'], z['Y'], z['M']
        R = len(F); P = 1000 if R >= 2000 else R // 2
        vF = F[P:].var(ddof=1)
        vlr = np.var(F[P:] - Y[P:, 0], ddof=1) / vF
        c = np.cov(F[:P], Y[:P, 1]); bn = c[0, 1] / c[1, 1]
        vnv = np.var(F[P:] - bn * Y[P:, 1], ddof=1) / vF
        vm = np.var(F[P:] - M[P:], ddof=1) / vF
        tY = Y[:, 0].mean() / (Y[:, 0].std(ddof=1) / np.sqrt(R)); tM = M.mean() / (M.std(ddof=1) / np.sqrt(R))
        rows.append(' & '.join(['Braess' if tag == 'braess_t6' else 'Sioux Falls, BPR', fint(N), fint(R), fnum(vm, 3), fnum(vlr, 3), fnum(vnv, 3),
                                fnum(float(z['Dmean'].mean()), 2), f'{tY:.2f}', f'{tM:.2f}']))
    open(f'{tex}/tab_agent_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # timing details table (min and IQR)
    rows = []
    for t in TAGS:
        for N in [1000, 10000, 100000]:
            r = TIM[f'{t}_{N}']
            cells = [LET[t] if N == 1000 else '', fint(N)]
            for k in ['agent_plain', 'agent_M1', 'agent_LRshadow', 'count_plain', 'count_M1', 'count_M1M2']:
                if k in r:
                    cells.append(f"{fnum(r[k]['median'] * 1e3, 3)} [{fnum(r[k]['q1'] * 1e3, 3)}, {fnum(r[k]['q3'] * 1e3, 3)}]")
                else:
                    cells.append('---')
            rows.append(' & '.join(cells))
    open(f'{tex}/tab_timing_rows.tex', 'w').write('\\\\\n'.join(rows) + '\n')
    # ------------------------------------------------------------------ write values
    with open(f'{tex}/values.tex', 'w') as f:
        for k in sorted(V):
            f.write(f'\\expandafter\\def\\csname val@{k}\\endcsname{{{V[k]}}}\n')
    json.dump(V, open(f'{tex}/values.json', 'w'), indent=1)
    print(len(V), 'values written')


if __name__ == '__main__':
    main()
