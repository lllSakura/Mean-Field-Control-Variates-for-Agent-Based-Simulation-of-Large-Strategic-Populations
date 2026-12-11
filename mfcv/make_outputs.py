"""Build every figure, table and in-text number of the manuscript from results/ and data/.
usage (inside the python kernel with figure-style loaded, or standalone): python mfcv/make_outputs.py <outdir>"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.style.use(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'paper.mplstyle'))   # house style of the published figures

OUT = sys.argv[1] if len(sys.argv) > 1 else 'paper'
V = {}

def fmt_sci(x, d=1):
    if x == 0 or not np.isfinite(x): return '0'
    e = int(np.floor(np.log10(abs(x)))); m = x / 10 ** e
    if -2 <= e <= 0: return f'{x:.{max(d+1-e,1)}f}' if e < 0 else f'{x:.{d+1}f}'
    return f'{m:.{d}f}\\times10^{{{e}}}'

def neg(v):
    v = str(v)
    return '\\ensuremath{-}' + v[1:] if len(v) > 1 and v[0] == '-' and (v[1].isdigit() or v[1] == '.') else v

def g4(x):
    """Four significant digits, never e-notation; thousands separated."""
    if not np.isfinite(x): return '---'
    if abs(x) >= 1000: return format(round(x), ',d').replace(',', '{,}')
    return f'{x:.4g}'

def put(k, v):
    v = neg(v)
    if '\\times' in v and not v.startswith('\\ensuremath'): v = '\\ensuremath{' + v + '}'
    V[k] = v

TB = [('braess_t6', 'B', 'Braess'), ('sioux_t0', 'S', 'Sioux Falls'), ('ride_t0', 'R', 'Ride-hailing'), ('sir_t1', 'E', 'Epidemic')]
E1 = {tg: json.load(open(f'results/e1_{tg}.json')) for tg, _, _ in TB if os.path.exists(f'results/e1_{tg}.json')}

# ---------- Table: testbeds
rows = []
for tg, code, name in TB:
    if tg not in E1: continue
    th = E1[tg]['theory']
    s2 = format(th['sigma2_F'], ',.0f').replace(',', '{,}')
    rows.append(f"{name} ({code}) & {th['n']} & {th['T']} & {th['pdim']} & {th['J_MF']:.2f} & {s2} & {th['rho2_naive']:.3f} & {th['R2_timedisagg']:.3f}")
open(os.path.join(OUT, 'tab_testbeds_rows.tex'), 'w').write(' \\\\\n'.join(rows))

# ---------- Figure 1: VRF vs N
SER = [('naive_shadow', 'Naive shadow', '#8c8c8c', 'o'), ('LR_shadow', 'LR shadow', '#1f5fa8', 's'),
       ('MFM1', 'Martingale, 1st order', '#d9731a', '^'), ('MFM2', 'Martingale, 2nd order', '#a3123b', '*')]
def fig_vrf():
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.4), sharex=False)
    for ax, (tg, code, name) in zip(axs.ravel(), TB):
        if tg not in E1: ax.set_visible(False); continue
        R = E1[tg]; th = R['theory']; Ns = np.array(sorted(int(n) for n in R['N']))
        for key, lab, col, mk in SER:
            vals = [R['N'][str(N)]['VRF'].get(key) for N in Ns]
            if any(v is None for v in vals): continue
            v = np.array([x[0] for x in vals]); lo = np.array([x[1] for x in vals]); hi = np.array([x[2] for x in vals])
            ax.errorbar(Ns, v, yerr=[v - lo, hi - v], color=col, marker=mk, ms=4.5 if mk != '*' else 6.5, lw=1.1, capsize=0, label=lab, zorder=3)
        if 'pred_LR' in th:
            pN = np.array(sorted(int(n) for n in th['pred_LR'] if int(n) <= Ns.max())); pv = np.array([th['pred_LR'][str(n)]['VRF'] for n in pN])
            ax.plot(pN, pv, color='#1f5fa8', ls='--', lw=0.9, label='LR shadow, formal prediction', zorder=2)
        ax.axhline(1 - th['rho2_naive'], color='#8c8c8c', ls=':', lw=0.9, label='Naive shadow, limit $1-\\rho_\\infty^2$', zorder=1)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(f"{name} ($n={th['n']}$)", loc='left')
        ax.set_xlabel('Population size $N$'); ax.set_ylabel('Variance-reduction factor')
        ax.margins(x=0.06)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ['pdf', 'png']: fig.savefig(os.path.join(OUT, 'figs', f'fig_vrf.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)

def slope_fit(Ns, v):
    Ns = np.log(np.asarray(Ns, float)); v = np.log(np.asarray(v, float)); return float(np.polyfit(Ns, v, 1)[0])

# ---------- Table: theory vs simulation
def tab_theory():
    rows = []
    for tg, code, name in TB:
        if tg not in E1: continue
        R = E1[tg]; th = R['theory']; Ns = sorted(int(n) for n in R['N'])
        big = [N for N in Ns if N >= 1000]; Nmax = max(Ns)
        r4 = R['N'].get('10000')
        nvar = r4['NvarF'] if r4 else np.nan
        naive_obs = R['N'][str(Nmax)]['VRF']['naive_shadow'][0]
        pl = th.get('pred_LR', {})
        def lr(N):
            o = R['N'].get(str(N)); p = pl.get(str(N), {}).get('VRF')
            return ('---' if o is None else f"{o['VRF']['LR_shadow'][0]:.3f}") + ' / ' + ('---' if p is None else f'{p:.3f}')
        sl = lambda key: f"{slope_fit(big, [R['N'][str(N)]['VRF'][key][0] for N in big]):.2f}" if all(key in R['N'][str(N)]['VRF'] for N in big) else '---'
        f4 = lambda x: (f'{x:,.0f}'.replace(',', '{,}') if x >= 1000 else f'{x:.1f}')
        rows.append(f"{code} & {f4(th['sigma2_F'])} & {f4(nvar)} & {1-th['rho2_naive']:.3f} & {naive_obs:.3f} & {lr(1000)} & {lr(10000)} & {neg(sl('LR_shadow'))} & {neg(sl('MFM1'))} & {neg(sl('MFM2'))}")
        put(f'slopeLR{code}', sl('LR_shadow')); put(f'slopeMone{code}', sl('MFM1')); put(f'slopeMtwo{code}', sl('MFM2'))
    open(os.path.join(OUT, 'tab_theory_rows.tex'), 'w').write(' \\\\\n'.join(rows))

def e1_values():
    for tg, code, name in TB + [('siouxbpr_t0', 'SB', 'Sioux BPR')]:
        if tg not in E1 and os.path.exists(f'results/e1_{tg}.json'): E1[tg] = json.load(open(f'results/e1_{tg}.json'))
        if tg not in E1: continue
        R = E1[tg]
        for N, r in R['N'].items():
            for key, short in [('MFM1', 'Mone'), ('MFM2', 'Mtwo'), ('LR_shadow', 'LR'), ('naive_shadow', 'naive'), ('input_CV', 'input'), ('initial_CV', 'init'), ('timedisagg_shadow', 'td'), ('MFM1_fit', 'Monefit'), ('MFM2_fit', 'Mtwofit')]:
                if key in r['VRF']:
                    x = r['VRF'][key][0]
                    put(f'vrf{short}{code}N{N}', fmt_sci(x, 1) if x < 0.01 else f'{x:.3f}')
                    put(f'gain{short}{code}N{N}', fmt_sci(1/x, 1) if 1/x >= 1e5 else (f'{1/x:,.0f}' if x < 0.1 else f'{1/x:.1f}'))
            bv = r['est_mean']['MFM1'] - R['theory']['J_MF']; put(f'bias{code}N{N}', f"{bv:.2f}" if abs(bv) >= 1 else f"{bv:.3f}")
            put(f'NvarF{code}N{N}', g4(r['NvarF']))
            put(f'dec{code}N{N}', f"{r['dec_max_mean']:.3f}")

# ---------- Figure 2: reference error
def fig_eps():
    if not os.path.exists('results/e2_braess_t6.json'): return
    E2 = json.load(open('results/e2_braess_t6.json'))
    base = E1['braess_t6']['N']
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    for ax, N in zip(axs, ['1000', '10000']):
        for mode, filled, lab in [('stop', True, 'early-stopped solver'), ('mis', False, 'misspecified congestion')]:
            rs = [r for r in E2 if r['mode'] == mode and N in r['N'] and r['eps_env'] > 0]
            if not rs: continue
            e = np.array([r['eps_env'] for r in rs]); o = np.argsort(e)
            for key, col, mk, nm in [('LR_shadow', '#1f5fa8', 's', 'LR shadow'), ('MFM1', '#d9731a', '^', 'Martingale, 1st order')]:
                v = np.array([r['N'][N][key][0] for r in rs])
                ax.plot(e[o], v[o], ls='none', marker=mk, ms=5, color=col, mfc=col if filled else 'white', label=f'{nm}, {lab}')
        rs = sorted([r for r in E2 if N in r['N'] and r['eps_env'] > 0], key=lambda r: r['eps_env'])
        e = np.array([r['eps_env'] for r in rs])
        ax.plot(e, [r['pred_LR'][N] for r in rs], color='#1f5fa8', ls='--', lw=0.9, label='LR shadow, prediction')
        conv = [r for r in E2 if r['mode'] == 'stop' and r['value'] == max(x['value'] for x in E2 if x['mode'] == 'stop')][0]
        v0 = conv['N'][N]['MFM1'][0]
        ax.plot(e, [r['floor_MFM1'] + v0 for r in rs], color='#d9731a', ls='--', lw=0.9, label='Martingale, prediction')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title('Braess network, $N=' + f'{int(N):,}'.replace(',', '{,}') + '$', loc='left')
        ax.set_xlabel('Reference environment error $\\max|\\tilde p-p|$')
    axs[0].set_ylabel('Variance-reduction factor')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ['pdf', 'png']: fig.savefig(os.path.join(OUT, 'figs', f'fig_eps.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)

# ---------- Figure 3 and table: design
def design_part():
    D = {}
    for pref, code in [('bdes', 'B'), ('sdes', 'E')]:
        f = f'results/design_{pref}.json'
        if os.path.exists(f): D[code] = json.load(open(f))
    if not D: return
    fig, axs = plt.subplots(2, len(D), figsize=(3.3 * len(D), 4.3), squeeze=False)
    rows = []
    cols = {'20': '#c6dbef', '50': '#9ecae1', '100': '#6baed6', '200': '#3182bd', '500': '#08519c', '1000': '#08306b'}
    for j, (code, Dd) in enumerate(D.items()):
        th = np.array(Dd['thetas']); JMF = np.array([x['J_MF'] for x in Dd['design']])
        ax = axs[0, j]
        for N, r in Dd['N'].items():
            mu = np.array(r['mean_cv']); se = np.array(r['se_cv']); c = cols.get(N, 'k'); base_ = mu.min()
            ax.errorbar(th, 100 * (mu - base_) / base_, yerr=196 * se / base_, color=c, marker='o', ms=3, lw=1, label=f'$N={N}$', zorder=3)
            ax.plot(th[int(np.argmin(mu))], -0.06 * (6 if code == 'B' else 30), marker='^', color=c, ms=6, ls='none', clip_on=False, zorder=4)
        ax.plot(th, 100 * (JMF - JMF.min()) / JMF.min(), color='k', ls='--', lw=1.2, label='Mean-field value', zorder=5)
        ax.set_ylim(-0.1 * (6 if code == 'B' else 30), 6 if code == 'B' else 30)
        ax.set_xlabel('Toll $\\theta$' if code == 'B' else 'Distancing subsidy $\\theta$')
        ax.set_ylabel('Excess cost over best design (%)')
        ax.set_title('Braess network: best toll vs. $N$' if code == 'B' else 'Epidemic: best subsidy vs. $N$', loc='left')
        ax = axs[1, j]
        for N in ['100', '1000']:
            if N not in Dd['N']: continue
            sel = Dd['N'][N]['selection']; ns = np.array(sorted(int(k) for k in sel))
            ax.plot(ns, [sel[str(k)]['PGS_plain'] for k in ns], color=cols[N], ls=':', marker='o', ms=3, label=f'Plain, $N={N}$')
            ax.plot(ns, [sel[str(k)]['PGS_cv'] for k in ns], color=cols[N], ls='-', marker='^', ms=4, label=f'Martingale CV, $N={N}$')
        ax.set_xscale('log', base=2); ax.set_ylim(0, 1.02); ax.set_xlabel('Replications per design'); ax.set_ylabel('Probability of good selection')
        for N, r in Dd['N'].items():
            sel = r['selection']; ns = sorted(int(k) for k in sel)
            need = lambda key: next((k for k in ns if sel[str(k)][key] >= 0.9), None)
            npl, ncv = need('PGS_plain'), need('PGS_cv')
            rows.append(f"{code} & {N} & {r['best']:g} & {r['best_MF']:g} & {r['best_MFb']:g} & {r['regret_MF']:.4f} & {('$>'+str(ns[-1])+'$') if npl is None else npl} & {('$>'+str(ns[-1])+'$') if ncv is None else ncv} & {np.median(r['VRF']):.4f}")
            put(f'des{code}N{N}best', f"{r['best']:g}"); put(f'des{code}N{N}mf', f"{r['best_MF']:g}"); put(f'des{code}N{N}regret', f"{r['regret_MF']:.3f}")
    ht, lt = axs[0, 0].get_legend_handles_labels()
    fig.legend(ht, lt, loc='upper center', ncol=7, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    for ext in ['pdf', 'png']: fig.savefig(os.path.join(OUT, 'figs', f'fig_design.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    open(os.path.join(OUT, 'tab_design_rows.tex'), 'w').write(' \\\\\n'.join(rows))


def g3(x):
    if x is None or not np.isfinite(x): return '---'
    if x >= 0.01: return f'{x:.3f}'
    e = int(np.floor(np.log10(x))); return f'${x/10**e:.1f}\\mathrm{{e}}{{{e}}}$'

def supp_tables():
    cols = [('naive_shadow', 'Naive'), ('timedisagg_shadow', 'Per-period'), ('LR_shadow', 'LR'), ('LR_shadow_fit', 'LR fit'),
            ('MFM1', '$M^{(1)}$'), ('MFM1_fit', '$M^{(1)}$ fit'), ('MFM2', '$M^{(2)}$'), ('MFM2_fit', '$M^{(2)}$ fit'), ('classic', 'Classical')]
    allTB = TB + [('siouxbpr_t0', 'SB', 'Sioux Falls, BPR variant')]
    for tg, code, name in allTB:
        f = f'results/e1_{tg}.json'
        if not os.path.exists(f): continue
        R = json.load(open(f)); rows = []
        for N in sorted(R['N'], key=int):
            r = R['N'][N]; v = r['VRF']
            cl = v.get('initial_CV', v.get('input_CV'))
            if code == 'R': cl = v.get('input_CV')
            vals = [g3(v[k][0]) if k in v else '---' for k, _ in cols[:-1]] + [g3(cl[0]) if cl else '---']
            rows.append(f"{int(N):,} & {r['R']:,} & {g4(r['NvarF'])} & " + ' & '.join(vals))
        head = 'N & $R$ & $N\\operatorname{Var}F_N$ & ' + ' & '.join(c[1] for c in cols)
        body = ' \\\\\n'.join(rows)
        open(os.path.join(OUT, f'tab_full_{code}.tex'), 'w').write(
            '\\begin{table}\n\\TABLE\n{Variance-Reduction Factors, ' + name + ' (' + f"$\\sigma_F^2={g4(R['theory']['sigma2_F'])}$, $J={R['theory']['J_MF']:.3f}$" + ')\\label{tab:full' + code + '}}\n'
            '{\\footnotesize\\begin{tabular}{@{}rrr' + 'r' * len(cols) + '@{}}\n\\hline\\up\n' + head + '\\down\\\\ \\hline\\up\n' + body + '\\down\\\\ \\hline\n\\end{tabular}}\n'
            '{``fit\'\' denotes a cross-fitted coefficient; other LR and martingale columns use $\\beta=1$. Per-period: regression on the $T+1$ per-period naive shadow costs. Classical: initial-condition control (epidemic) or zone-level demand totals (ride-hailing).}\n\\end{table}\n')
        if code == 'SB':
            th = R['theory']; r1 = R['N'].get('1000')
            put('bprJ', f"{th['J_MF']:.2f}"); put('bprJNthousand', f"{r1['est_mean']['MFM1_fit']:.2f}" if r1 else '---')
            put('bprNvarFthousand', g4(r1['NvarF']) if r1 else '---'); put('bprsigma', g4(th['sigma2_F']))

def write_values():
    with open(os.path.join(OUT, 'values.tex'), 'w') as f:
        for k, v in sorted(V.items()):
            if k.startswith('_'): continue
            f.write('\\expandafter\\def\\csname val@%s\\endcsname{%s}\n' % (k, v))
    json.dump(V, open(os.path.join(OUT, 'values.json'), 'w'), indent=1)

if __name__ == '__main__':
    os.makedirs(os.path.join(OUT, 'figs'), exist_ok=True)
    extra = json.load(open('results/extra_values.json')) if os.path.exists('results/extra_values.json') else {}
    for k, v in extra.items(): put(k, v) if isinstance(v, str) else V.__setitem__(k, v)
    fig_vrf(); tab_theory(); e1_values(); fig_eps(); design_part(); supp_tables(); write_values()
    print(len(V), 'values')
