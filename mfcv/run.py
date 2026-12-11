
import sys, os, json, time, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mfcv.winperf import unthrottle; unthrottle()
import numpy as np
from mfcv import engine as E

def main(jobfile):
    job = json.load(open(jobfile))
    d = np.load(job['inputs'], allow_pickle=False)
    mod = importlib.import_module(job['module'])
    envp, phif, draweta = mod.envp, mod.phif, mod.draweta
    args = [d[k] for k in ['m0cum','Aptr','Aidx','Acum','Bptr','Bidx','Bcum']]
    T, n, pdim = int(d['T']), int(d['n']), int(d['pdim'])
    out = {}
    t0 = time.time()
    if job.get('mfm', False):
        F, M = E.simulate_mfm(job['N'], job['R'], job['seed'], T, n, pdim, *args, d['hM'], d['AhM'], d['BhM'], d['kM'], d['etabar'], d['m0'],
                              envp, phif, draweta, d['par'], d['ipar'])
        out['F'] = F; out['M'] = M
    elif job.get('plain', False):
        F = E.simulate_plain(job['N'], job['R'], job['seed'], T, n, pdim, *args, envp, phif, draweta, d['par'], d['ipar'])
        out['F'] = F
    else:
        res = E.simulate(job['N'], job['R'], job['seed'], T, n, pdim, *args, d['pref'], d['mref'], d['etabar'], d['W'], d['Weta'], d['cnaive'],
                         d['hM'], d['AhM'], d['BhM'], d['kM'], d['m0'], envp, phif, draweta, d['par'], d['ipar'], bool(job.get('store', False)))
        for k, v in zip(['F','Ft','Y','Pt','M','D','CR','CS','ET'], res): out[k] = v
        if not job.get('store', False):
            for k in ['CR','CS','ET']: out.pop(k)
    out['wall'] = np.array(time.time() - t0)
    np.savez_compressed(job['out'], **out)

if __name__ == '__main__':
    main(sys.argv[1])
