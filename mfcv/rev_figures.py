"""Figures 1-3 of the revised manuscript.

usage: python -m mfcv.rev_figures <rev results dir> <archive dir> <out dir>
Reads results/rev/{e1c/summary.json, eps/eps_summary.json, agent/, design/} and the archived agent-level results
(e1_*.json, e2_braess_t6.json); writes fig_vrf.pdf, fig_eps.pdf and fig_design.pdf (and 300-dpi PNG copies)."""
import sys, os, json, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 7, 'xtick.labelsize': 8,
                     'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.titlelocation': 'left', 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans', 'savefig.bbox': 'tight'})
COL = dict(M1='#1f4e9c', M2='#6a3d9a', frozen='#8c8c8c', LR='#d95f02', naive='#e6ab02')
MC = {'stop': '#1f4e9c', 'mis': '#41ab5d', 'misd': '#d95f02', 'scaled': '#6a3d9a', 'exact': 'k'}
MK = {'braess': 'o', 'sir': 'D'}


def panel_letter(ax, s, dx=-0.18, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')


def fig_vrf(rev, arch_dir, out):
    SUM = json.load(open(f'{rev}/e1c/summary.json'))
    arch = {t: json.load(open(f'{arch_dir}/e1_{t}.json')) for t in ['braess_t6', 'sioux_t0', 'ride_t0', 'sir_t1', 'siouxbpr_t0']}
    BPRA = {}
    for p in sorted(glob.glob(f'{rev}/agent/siouxbpr_t0_agent_N*.npz')):
        N = int(p.split('_N')[-1][:-4]); z = np.load(p); F, Y = z['F'], z['Y']
        BPRA[N] = float(np.var(F - Y[:, 0], ddof=1) / F.var(ddof=1))

    def series(src, tag, key):
        Ns = sorted(int(n) for n in src[tag]['N']); v = [src[tag]['N'][str(N)]['VRF'].get(key) for N in Ns]
        keep = [i for i, x in enumerate(v) if x is not None]
        return np.array([Ns[i] for i in keep]), np.array([v[i] for i in keep])

    def errplot(ax, N, v, col, mk, lab, ls='-', mfc=None):
        ax.errorbar(N, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=col, marker=mk, ms=3.5, lw=1.1, ls=ls, label=lab,
                    capsize=0, mfc=mfc if mfc else col)
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6))
    panels = [('braess_t6', 'Braess', 'a'), ('sioux_t0', 'Sioux Falls', 'b'), ('ride_t0', 'Ride-hailing', 'c'), ('sir_t1', 'Epidemic', 'd'),
              ('siouxbpr_t0', 'Sioux Falls, BPR (stress test)', 'e')]
    for ax, (tag, title, let) in zip(axes.flat, panels):
        N, v = series(SUM, tag, 'MFM1'); errplot(ax, N, v, COL['M1'], 'o', r'$M^{(1)}$ (count)')
        N, v = series(SUM, tag, 'M2')
        if len(N):
            errplot(ax, N, v, COL['M2'], 's', r'$M^{(2)}$ (count)')
        N, v = series(SUM, tag, 'frozen_k'); errplot(ax, N, v, COL['frozen'], 'v', 'private values $r_t$ (count)', ls='--')
        if tag != 'siouxbpr_t0':
            N, v = series(arch, tag, 'LR_shadow'); errplot(ax, N, v, COL['LR'], 'D', 'LR shadow (agent)', mfc='white')
            N, v = series(arch, tag, 'naive_shadow'); errplot(ax, N, v, COL['naive'], '^', 'naive shadow (agent)', mfc='white')
            pr = arch[tag]['theory'].get('pred_LR')
            if pr and tag != 'sioux_t0':
                Np = np.array(sorted(int(k) for k in pr))
                ax.plot(Np, [pr[str(k)]['VRF'] for k in Np], color=COL['LR'], ls=':', lw=1.0, label='formal prediction, LR shadow')
            ax.axhline(1 - arch[tag]['theory']['rho2_naive'], color=COL['naive'], ls=':', lw=0.8)
        else:
            Nb = np.array(sorted(BPRA)); ax.plot(Nb, [BPRA[k] for k in Nb], color=COL['LR'], marker='D', ms=3.5, lw=1.1, mfc='white')
        ax.axhline(1.0, color='k', lw=0.6, alpha=0.5)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title); ax.set_xlim(70, 1.4e6); ax.margins(y=0.08)
        panel_letter(ax, let)
    ax = axes.flat[5]
    mk = dict(braess_t6=('o', '#1f4e9c', 'B'), sioux_t0=('s', '#2c7fb8', 'S'), ride_t0=('^', '#41ab5d', 'R'), sir_t1=('D', '#d95f02', 'E'),
              siouxbpr_t0=('v', '#8c8c8c', 'S-BPR'))
    for tag, (m, c, lab) in mk.items():
        N, v = series(SUM, tag, 'MFM1'); ax.plot(N, N * v[:, 0], marker=m, color=c, ms=3.5, lw=1.0, label=lab)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(r'$N\times$VRF of $M^{(1)}$'); ax.set_xlim(70, 1.4e6); ax.set_ylim(3, 1.5e6)
    ax.legend(loc='upper left', ncol=3, handlelength=1.2, columnspacing=0.6, borderaxespad=0.2)
    panel_letter(ax, 'f')
    for ax in axes[1]:
        ax.set_xlabel('Population size $N$')
    for ax in axes[:, 0]:
        ax.set_ylabel('VRF (lower is better)')
    axes[1, 2].set_ylabel(r'$N\times$VRF')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f'{out}/fig_vrf.pdf'); fig.savefig(f'{out}/fig_vrf.png', dpi=300); plt.close(fig)


def fig_eps(rev, arch_dir, out):
    E = json.load(open(f'{rev}/eps/eps_summary.json')); e2a = json.load(open(f'{arch_dir}/e2_braess_t6.json'))
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.45))
    ax = axes[0]
    for name in ['braess', 'sir']:
        recs = E[name]['recs']
        for N in ['1000', '10000', '100000']:
            rows = E[name]['N'][N]; v0 = rows[0]['VRF']
            for rec, r in zip(recs, rows):
                if r is None or rec['mode'] == 'exact':
                    continue
                ax.plot(v0 + rec['floor'], r['VRF'], MK[name], color=MC[rec['mode']], ms=3, mfc='none' if name == 'sir' else MC[rec['mode']], alpha=0.85)
    lim = [1e-5, 1e2]; ax.plot(lim, lim, color='k', lw=0.6, alpha=0.6); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r'Predicted VRF$(0)+e_w^2/\sigma_F^2$'); ax.set_ylabel('Observed VRF of $M^{(1)}$')
    hl = [Line2D([], [], marker='o', ls='', color=MC[k], ms=3.5, label=l) for k, l in [('stop', 'stopped solver'), ('mis', 'misspec. flow'),
                                                                                       ('misd', 'misspec. derivatives'), ('scaled', r'$\varepsilon\propto N^{-1/2}$')]]
    hl += [Line2D([], [], marker='o', ls='', color='k', ms=3.5, label='Braess'), Line2D([], [], marker='D', ls='', color='k', mfc='none', ms=3.5, label='epidemic')]
    ax.legend(handles=hl, loc='upper left', fontsize=6.5, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.25)
    panel_letter(ax, 'a', dx=-0.30, dy=1.03)
    ax = axes[1]
    recs = E['braess']['recs']; rows = E['braess']['N']['10000']
    for mode in ['stop', 'mis', 'misd']:
        pts = sorted((rec['eps_flow_l1'], r['VRF']) for rec, r in zip(recs, rows) if rec['mode'] == mode and rec['eps_flow_l1'] > 5e-5)
        ax.plot(*zip(*pts), 'o', color=MC[mode], ms=3)
    pts = sorted((r['eps_env'], r['N']['10000']['LR_shadow'][0]) for r in e2a if '10000' in r['N'] and r['eps_env'] > 5e-5)
    ax.plot(*zip(*pts), 'D', color=COL['LR'], ms=3, mfc='white')
    ax.axhline(rows[0]['VRF'], color=COL['M1'], lw=0.6, ls=':')
    ax.text(1.2e-4, rows[0]['VRF'] * 1.9, r'$M^{(1)}$, exact weights', fontsize=6.5, color=COL['M1'])
    ax.text(1.2e-4, 0.012, r'LR shadow vs $\varepsilon_p$', fontsize=6.5, color=COL['LR'])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(r'Reference error $\varepsilon$ or $\varepsilon_p$'); ax.set_ylabel(r'VRF (Braess, $N=10^4$)')
    panel_letter(ax, 'b')
    ax = axes[2]
    for name, c0, lab in [('braess', '#1f4e9c', 'B'), ('sir', '#d95f02', 'E')]:
        recs = E[name]['recs']; Ns = [1000, 10000, 100000]
        ex = [E[name]['N'][str(N)][0]['VRF'] * N for N in Ns]; ax.plot(Ns, ex, '-', color=c0, lw=1.3)
        ax.text(1.15e5, ex[-1], f'{lab}, exact', fontsize=6.5, color=c0, va='center')
        for cc, ls in [(1.0, '--'), (3.0, '-.')]:
            y = []
            for N in Ns:
                j = [i for i, rec in enumerate(recs) if rec['mode'] == 'scaled' and rec['value'] == cc and rec['N'] == N][0]
                y.append(E[name]['N'][str(N)][j]['VRF'] * N)
            ax.plot(Ns, y, ls, color=c0, lw=1.0, marker='o', ms=2.5)
            if name == 'braess':
                ax.text(1.15e5, y[-1], f'c = {cc:g}', fontsize=6.5, color=c0, va='center')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(7e2, 6e5); ax.set_xlabel('Population size $N$'); ax.set_ylabel(r'$N\times$VRF of $M^{(1)}$')
    panel_letter(ax, 'c')
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f'{out}/fig_eps.pdf'); fig.savefig(f'{out}/fig_eps.png', dpi=300); plt.close(fig)


def fig_design(rev, out):
    DB = json.load(open(f'{rev}/design/analysis_bdes.json')); DE = json.load(open(f'{rev}/design/analysis_sdes.json'))
    PB = json.load(open(f'{rev}/design/bdes_prep.json')); PE = json.load(open(f'{rev}/design/sdes_prep.json'))
    C3 = dict(plain='#7f7f7f', M1='#1f4e9c', M2='#6a3d9a'); NC = ['#fdae61', '#d95f02', '#7f2704']

    def excess(ax, D, P, Ns, xlab, let, loc):
        th = np.array(D[str(Ns[0])]['thetas']); hs = []
        for N, c in zip(Ns, NC):
            x = D[str(N)]; mu = np.array(x['mu']); se = np.array(x['se']); i0 = int(np.argmin(mu))
            ex = 100 * (mu - mu[i0]) / mu[i0]; sd = 100 * np.sqrt(se ** 2 + se[i0] ** 2) / mu[i0]; sd[i0] = 0
            good = np.isin(th, x['sets']['0.001']['good'])
            ax.errorbar(th, ex, yerr=2 * sd, color=c, lw=1.0, capsize=0)
            ax.plot(th[good], ex[good], 'o', color=c, ms=3.5); ax.plot(th[~good], ex[~good], 'o', color=c, ms=3.5, mfc='white')
            hs.append(Line2D([], [], color=c, lw=1.0, label=f'$N={N:,}$'.replace(',', '{,}')))
        J = np.array([p['J_MF'] for p in P]); exm = 100 * (J - J.min()) / J.min()
        ax.plot(th, exm, '--', color='k', lw=0.9); hs.append(Line2D([], [], color='k', ls='--', lw=0.9, label='mean field'))
        ax.axhspan(0, 0.1, color='#d9d9d9', alpha=0.6, lw=0)
        ax.set_yscale('symlog', linthresh=0.1, linscale=0.6); ax.set_ylim(-0.1, 60)
        ax.legend(handles=hs, loc=loc, fontsize=7, handlelength=1.4, borderaxespad=0.2, labelspacing=0.3)
        ax.set_xlabel(xlab); ax.set_ylabel('Excess cost over best (%)'); panel_letter(ax, let)
        return th

    def pgs(ax, D, N, let, title):
        x = D[str(N)]; ns = sorted(int(k) for k in x['ea'])
        for k, ls in [('plain', '-'), ('M1', '-'), ('M2', '-'), ('plain_crn', '--'), ('M1_crn', '--')]:
            if k not in x['ea'][str(ns[0])]:
                continue
            p = np.array([x['ea'][str(n)][k]['PGS'] for n in ns])
            lo = np.array([x['ea'][str(n)][k]['PGS_ci'][0] for n in ns]); hi = np.array([x['ea'][str(n)][k]['PGS_ci'][1] for n in ns])
            c = C3[k.split('_')[0]]
            ax.plot(ns, p, ls, color=c, lw=1.1, marker='o' if ls == '-' else None, ms=2.5); ax.fill_between(ns, lo, hi, color=c, alpha=0.18, lw=0)
        ax.axhline(0.9, color='k', lw=0.6, ls=':')
        ax.set_xscale('log', base=2); ax.set_xticks([2, 8, 32, 128, 512]); ax.set_xticklabels(['2', '8', '32', '128', '512'])
        ax.set_ylim(0, 1.03); ax.set_xlabel('Replications per design $n$'); ax.set_ylabel('P(good selection)')
        ax.set_title(title, fontsize=8); panel_letter(ax, let)
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.5))
    th = excess(axes[0, 0], DB, PB, [20, 100, 1000], r'Braess toll $\theta$', 'a', 'upper right'); axes[0, 0].set_xlim(-0.5, 19)
    pgs(axes[0, 1], DB, 100, 'b', r'Braess, $N=100$'); pgs(axes[0, 2], DB, 1000, 'c', r'Braess, $N=1{,}000$')
    excess(axes[1, 0], DE, PE, [50, 200, 1000], r'Epidemic subsidy $\theta$', 'd', 'lower right'); axes[1, 0].set_xlim(-0.25, 11)
    axes[1, 0].set_xticks([0, 2, 4, 6])
    pgs(axes[1, 1], DE, 100, 'e', r'Epidemic, $N=100$'); pgs(axes[1, 2], DE, 1000, 'f', r'Epidemic, $N=1{,}000$')
    hl = [Line2D([], [], color=C3['plain'], marker='o', ms=2.5, label='plain'), Line2D([], [], color=C3['M1'], marker='o', ms=2.5, label='$M^{(1)}$'),
          Line2D([], [], color=C3['M2'], marker='o', ms=2.5, label='$M^{(2)}$'), Line2D([], [], color='k', ls='--', label='with CRN'),
          Line2D([], [], color='k', marker='o', ls='', ms=3.5, label='good design'),
          Line2D([], [], color='k', marker='o', ls='', mfc='white', ms=3.5, label='not good')]
    fig.legend(handles=hl, loc='lower center', ncol=6, fontsize=7, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6, h_pad=0.8)
    fig.savefig(f'{out}/fig_design.pdf'); fig.savefig(f'{out}/fig_design.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    rev, arch_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    fig_vrf(rev, arch_dir, out); fig_eps(rev, arch_dir, out); fig_design(rev, out)
    print('figures written to', out)
