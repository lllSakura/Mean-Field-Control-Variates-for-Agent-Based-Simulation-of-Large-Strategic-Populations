"""Aggregation of the revision experiments into the summary files read by rev_outputs and rev_figures.

usage:
  python -m mfcv.rev_summaries e1c     <rev dir>    # e1c/<tag>_N*.npz            -> e1c/summary.json
  python -m mfcv.rev_summaries eps     <rev dir>    # eps/<name>_eps_N*.npz        -> eps/eps_summary.json
  python -m mfcv.rev_summaries design  <rev dir>    # design pools and references  -> design/analysis_{bdes,sdes}.json
  python -m mfcv.rev_summaries diag    <rev dir>    # diagnostics                  -> diag.json, multistart.json
  python -m mfcv.rev_summaries agent   <rev dir>    # agent-level reruns with recorded seeds -> agent/*.npz
  python -m mfcv.rev_summaries siouxtop <rev dir>   # Sioux Falls top-4 instance inputs -> siouxtop/
All randomness uses fixed seeds, so rerunning a stage on the same machine reproduces its output exactly."""
import sys, os, json, time
import numpy as np
from . import rev_analysis as RA, rev_design_an as DA, rev_misc as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E1C_TAGS = ['braess_t6', 'sioux_t0', 'ride_t0', 'sir_t1', 'siouxbpr_t0']
E1C_NS = [100, 316, 1000, 3162, 10000, 31623, 100000, 316228, 1000000]


def e1c(rev):
    out = {}
    for tag in E1C_TAGS:
        out[tag] = RA.summarise_e1c(os.path.join(rev, 'e1c'), tag, E1C_NS)
        print('e1c', tag, flush=True)
    json.dump(out, open(os.path.join(rev, 'e1c', 'summary.json'), 'w'), indent=1)


def eps(rev):
    out = {}
    for name in ['braess', 'sir']:
        refs = json.load(open(os.path.join(rev, 'eps', f'{name}_eps_refs.json')))
        res = dict(sigma2=refs['sigma2'], recs=refs['recs'], N={})
        for N in [1000, 10000, 100000]:
            z = np.load(os.path.join(rev, 'eps', f'{name}_eps_N{N}.npz')); F, M = z['F'], z['M']
            rows = []
            for j, rec in enumerate(refs['recs']):
                if rec['mode'] == 'scaled' and rec['N'] != N:
                    rows.append(None); continue
                v = RA.vrf_ci(F, M[:, j])
                rows.append(dict(VRF=v[0], lo=v[1], hi=v[2], t=RA.tstat(M[:, j])))
            res['N'][str(N)] = rows
        out[name] = res
    json.dump(out, open(os.path.join(rev, 'eps', 'eps_summary.json'), 'w'), indent=1)


def _full(DES, prefix, Ns, crnNs, knNs, kn_reps=200):
    out = {}
    for N in Ns:
        t0 = time.time()
        ref = DA.reference(DES, prefix, N); mu = np.array(ref['mu']); th = np.array(ref['thetas'])
        z = np.load(f'{DES}/{prefix}_pool_N{N}.npz'); F, M1, Q = z['F'], z['M1'], z['Q']
        rc = lambda P: P - P.mean(1, keepdims=True) + mu[:, None]
        good = np.array([t in ref['sets']['0.001']['good'] for t in th]); best = int(np.argmin(mu)); tol = ref['sets']['0.001']['tol_abs']
        pools = {'plain': rc(F), 'M1': rc(F - M1), 'M2': rc(F - M1 - Q)}
        ref['VRF_pool'] = {k: (np.var(v, 1) / np.var(F, 1)).tolist() for k, v in pools.items()}
        ea = {k: DA.equal_alloc(pools['plain'], pools[k], mu, good, best, np.random.default_rng(11)) for k in ['M1', 'M2']}
        ref['need'] = dict(plain=DA.first_budget(ea['M1'], 'plain'), M1=DA.first_budget(ea['M1'], 'cv'), M2=DA.first_budget(ea['M2'], 'cv'))
        ref['ea'] = {n: dict(plain=ea['M1'][n]['plain'], M1=ea['M1'][n]['cv'], M2=ea['M2'][n]['cv']) for n in ea['M1']}
        if N in crnNs:
            c = np.load(f'{DES}/{prefix}_crn_N{N}.npz'); Fc, Mc = c['F'], c['M1']
            eac = DA.equal_alloc(rc(Fc), rc(Fc - Mc), mu, good, best, np.random.default_rng(12), paired=True)
            ref['need_crn'] = dict(plain=DA.first_budget(eac, 'plain'), M1=DA.first_budget(eac, 'cv'))
            for n in eac:
                ref['ea'][n].update(plain_crn=eac[n]['plain'], M1_crn=eac[n]['cv'])
            ru = int(np.argsort(mu)[1])
            ref['var_diff'] = dict(plain_indep=float(F[best].var() + F[ru].var()), plain_crn=float(np.var(Fc[best] - Fc[ru])),
                                   M1_indep=float((F - M1)[best].var() + (F - M1)[ru].var()), M1_crn=float(np.var((Fc - Mc)[best] - (Fc - Mc)[ru])))
        if N in knNs:
            kn = {}; rng = np.random.default_rng(13)
            for k in ['plain', 'M1', 'M2']:
                kn[k] = DA.kn_study(pools[k], mu, good, best, tol, rng, reps=kn_reps)
            if N in crnNs:
                kn['plain_crn'] = DA.kn_study(rc(Fc), mu, good, best, tol, rng, reps=kn_reps, paired=True)
                kn['M1_crn'] = DA.kn_study(rc(Fc - Mc), mu, good, best, tol, rng, reps=kn_reps, paired=True)
            ref['kn'] = kn
        out[str(N)] = ref
        print(prefix, N, 'best', ref['best'], 'need', ref['need'], '%.0fs' % (time.time() - t0), flush=True)
    json.dump(out, open(f'{DES}/analysis_{prefix}.json', 'w'), indent=1)
    return out


def design(rev):
    DES = os.path.join(rev, 'design')
    _full(DES, 'bdes', [20, 50, 100, 200, 500, 1000], [100, 1000], [100, 500, 1000])
    _full(DES, 'sdes', [50, 100, 200, 500, 1000], [100, 1000], [500, 1000])


def diag(rev):
    d = dict(ride=RM.ride_diag(ROOT, [100, 316, 1000, 10000], 2000), sir=RM.sir_diag(ROOT, [50, 100, 316, 1000, 10000], 4000),
             ride_bias=RM.bias_with_inputs(ROOT, 'ride_t0'), sir_terminal=RM.sir_terminal_variant(1.0))
    json.dump(d, open(os.path.join(rev, 'diag.json'), 'w'), indent=1)
    ms = {k: RM.multistart(k, th, K=5) for k, th in [('braess', 6.0), ('sir', 1.0), ('ride', 0.0), ('sioux', 0.0)]}
    json.dump(ms, open(os.path.join(rev, 'multistart.json'), 'w'), indent=1)


def agent(rev):
    out = os.path.join(rev, 'agent')
    RM.agent_shadow(ROOT, 'siouxbpr_t0', [100, 316, 1000, 3162, 10000], [2000, 2000, 2000, 2000, 1000], out, 7_000_000)
    RM.agent_shadow(ROOT, 'braess_t6', [1000, 3162], [4000, 4000], out, 8_000_000)


def siouxtop(rev):
    RM.sioux_top4(os.path.join(rev, 'siouxtop'))


if __name__ == '__main__':
    {'e1c': e1c, 'eps': eps, 'design': design, 'diag': diag, 'agent': agent, 'siouxtop': siouxtop}[sys.argv[1]](sys.argv[2])
