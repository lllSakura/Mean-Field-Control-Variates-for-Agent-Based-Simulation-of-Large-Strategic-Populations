"""Single-core wall-clock time per replication: plain ABM, ABM + first-order martingale control, ABM + shadows + controls.
usage: python mfcv/timing.py <tag> <module> <N> <R> <out.json>"""
import sys, os, json, time, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import engine as E

def main():
    tag, module, N, R, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    d = np.load(f'data/{tag}.npz'); mod = importlib.import_module(module)
    T, n, pdim = int(d['T']), int(d['n']), int(d['pdim'])
    args = [d[k] for k in ['m0cum', 'Aptr', 'Aidx', 'Acum', 'Bptr', 'Bidx', 'Bcum']]
    f = lambda NN, RR, s: E.simulate_plain(NN, RR, s, T, n, pdim, *args, mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'])
    g = lambda NN, RR, s: E.simulate_mfm(NN, RR, s, T, n, pdim, *args, d['hM'], d['AhM'], d['BhM'], d['kM'], d['etabar'], d['m0'],
                                          mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'])
    h = lambda NN, RR, s: E.simulate(NN, RR, s, T, n, pdim, *args, d['pref'], d['mref'], d['etabar'], d['W'], d['Weta'], d['cnaive'],
                                      d['hM'], d['AhM'], d['BhM'], d['kM'], d['m0'], mod.envp, mod.phif, mod.draweta, d['par'], d['ipar'], False)
    fns = [('plain', f), ('mfm', g), ('shadow', h)]
    for name, fn in fns: fn(10, 1, 1)                  # compile
    times = {name: [] for name, _ in fns}
    for rnd in range(15):                              # interleaved short blocks; minimum is robust to interference
        for name, fn in fns:
            t0 = time.perf_counter(); fn(N, R, 100 + rnd); times[name].append((time.perf_counter() - t0) / R)
    res = {name: float(np.min(v)) for name, v in times.items()}
    res.update({name + '_median': float(np.median(v)) for name, v in times.items()})
    rec = json.load(open(out)) if os.path.exists(out) else {}
    rec[f'{tag}_{N}'] = res
    json.dump(rec, open(out, 'w'), indent=1); print(tag, N, res)

if __name__ == '__main__':
    main()
