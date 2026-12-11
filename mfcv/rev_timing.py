"""Revision timing study: wall-clock time per replication at matched N for every implementation.

Implementations: agent plain, agent + M1 (simulate_mfm), agent + LR shadow only (simulate_shadow_lr),
count plain, count + M1, count + M1 + M2 (models without inputs and n <= 20).
For each (testbed, N) the implementations are run in K rounds; within a round their order is randomised and
each runs one block of B replications with a fresh seed. Reported: per-replication median, quartiles and minimum
over rounds, and the median and quartiles of the within-round paired ratios to the matching plain build.
Run single-threaded on an otherwise idle core.
usage: python -m mfcv.rev_timing <tag> <Ns comma> <K> <target seconds per block> <out.json>"""
import sys, os, json, time, platform
import numpy as np
from . import engine as E, counts as CT, npzmodel as NM


def main():
    tag, Ns, K, target, out = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model, d, mod, m, P, _ = NM.load(os.path.join(root, 'data', tag + '.npz'), tag)
    T, n, pdim = model.T, model.n, model.pdim
    args = [d[k] for k in ['m0cum', 'Aptr', 'Aidx', 'Acum', 'Bptr', 'Bidx', 'Bcum']]
    Apr = CT.probs_from_cum(d['Aptr'], d['Aidx'], d['Acum']); Bpr = CT.probs_from_cum(d['Bptr'], d['Bidx'], d['Bcum'])
    ws1 = CT.stack_sets([CT.weight_set(d, d['hM'], d['kM'])])
    H = None
    th = os.path.join(os.path.dirname(out), '..', 'e1c', f'{tag}_theory.npz')
    if pdim == 0 and n <= 20 and os.path.exists(th):
        H = np.load(th)['H']
    if H is not None:
        dA, dB, dAB = CT.h2_diags(d, H)
    z1 = np.zeros((1, 1)); z3 = np.zeros((1, 1, 1))
    fns = {
        'agent_plain': lambda N, R, s: E.simulate_plain(N, R, s, T, n, pdim, *args, mod.envp, mod.phif, mod.draweta, d['par'], d['ipar']),
        'agent_M1': lambda N, R, s: E.simulate_mfm(N, R, s, T, n, pdim, *args, d['hM'], d['AhM'], d['BhM'], d['kM'], d['etabar'], d['m0'],
                                                   mod.envp, mod.phif, mod.draweta, d['par'], d['ipar']),
        'agent_LRshadow': lambda N, R, s: E.simulate_shadow_lr(N, R, s, T, n, pdim, *args, d['pref'], d['mref'], d['etabar'],
                                                                np.ascontiguousarray(d['W'][0]), np.ascontiguousarray(d['Weta'][0]),
                                                                mod.envp, mod.phif, mod.draweta, d['par'], d['ipar']),
        'count_plain': lambda N, R, s: CT.sim_counts_plain(N, R, s, T, n, pdim, d['m0'], d['Aptr'], d['Aidx'], Apr, d['Bptr'], d['Bidx'], Bpr,
                                                           mod.envp, mod.phif, mod.draweta, d['par'], d['ipar']),
        'count_M1': lambda N, R, s: CT.sim_counts(N, R, s, T, n, pdim, d['m0'], d['Aptr'], d['Aidx'], Apr, d['Bptr'], d['Bidx'], Bpr,
                                                  *ws1, d['etabar'], False, z3, z1, z1, z1, d['mref'], mod.envp, mod.phif, mod.draweta,
                                                  d['par'], d['ipar'], False, False),
    }
    if H is not None:
        Hh = np.ascontiguousarray(H)
        fns['count_M1M2'] = lambda N, R, s: CT.sim_counts(N, R, s, T, n, pdim, d['m0'], d['Aptr'], d['Aidx'], Apr, d['Bptr'], d['Bidx'], Bpr,
                                                          *ws1, d['etabar'], True, Hh, dA, dB, dAB, d['mref'], mod.envp, mod.phif,
                                                          mod.draweta, d['par'], d['ipar'], False, False)
    for f in fns.values():
        f(20, 1, 1)                                       # compile
    rec = json.load(open(out)) if os.path.exists(out) else {}
    rec['_machine'] = dict(platform=platform.platform(), processor=platform.processor(), python=platform.python_version(),
                           cpu_count=os.cpu_count(), numba=__import__('numba').__version__, numpy=np.__version__)
    rng = np.random.default_rng(7)
    for N in Ns:
        # block sizes so that one block takes about `target` seconds
        B = {}
        for name, f in fns.items():
            t0 = time.perf_counter(); f(N, 1, 99); dt = time.perf_counter() - t0
            B[name] = int(max(1, min(20000, target / max(dt, 1e-7))))
        times = {name: [] for name in fns}
        for kround in range(K):
            order = list(fns); rng.shuffle(order)
            for name in order:
                t0 = time.perf_counter(); fns[name](N, B[name], 1000 + kround); times[name].append((time.perf_counter() - t0) / B[name])
        res = {}
        for name, v in times.items():
            v = np.array(v)
            res[name] = dict(B=B[name], median=float(np.median(v)), q1=float(np.quantile(v, 0.25)), q3=float(np.quantile(v, 0.75)),
                             min=float(v.min()), all=v.tolist())
        for name in fns:
            base = 'agent_plain' if name.startswith('agent') else 'count_plain'
            r = np.array(times[name]) / np.array(times[base])
            res[name]['ratio_median'] = float(np.median(r)); res[name]['ratio_q1'] = float(np.quantile(r, 0.25)); res[name]['ratio_q3'] = float(np.quantile(r, 0.75))
            r2 = np.array(times[name]) / np.array(times['count_plain'])
            res[name]['ratio_to_count_plain_median'] = float(np.median(r2))
        rec[f'{tag}_{N}'] = res
        json.dump(rec, open(out, 'w'), indent=1)
        print(tag, N, {k: '%.4g ms (x%.2f)' % (1e3 * v['median'], v['ratio_median']) for k, v in res.items()}, flush=True)


if __name__ == '__main__':
    main()
