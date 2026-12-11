
import os, sys, json, subprocess, time
import numpy as np
from mfcv import engine as E, core as C

def export_inputs(model, path, pref=None, mref=None, adj=None, Wlist=None, Weta=None, cnaive=None):
    T, n = model.T, model.n; pd = max(model.pdim, 1)
    Ap, Ai, Ac = E.pack_rows(model.A, n); Bp, Bi, Bc = E.pack_rows(model.B, n)
    m0c = np.cumsum(model.m0); m0c[-1] = 1.0 + 1e-12
    etabar = np.array([model.eta_mean(t) for t in range(T)]).reshape(T, pd)
    np.savez(path, m0cum=m0c, Aptr=Ap, Aidx=Ai, Acum=Ac, Bptr=Bp, Bidx=Bi, Bcum=Bc, pref=pref, mref=mref, etabar=etabar,
             W=np.ascontiguousarray(np.array(Wlist)), Weta=np.ascontiguousarray(np.array(Weta).reshape(len(Wlist), T, pd)),
             cnaive=cnaive, hM=adj['h'], AhM=adj['Ah'], BhM=adj['Bh'], kM=adj['k'].reshape(T, pd), m0=model.m0,
             par=model.par, ipar=model.ipar, T=T, n=n, pdim=model.pdim)

def run_jobs(jobs, nproc=16, poll=1.0, warm=False, skip_existing=True):
    """jobs: list of dicts with keys inputs,module,N,R,seed,out[,store,plain,mfm]. Runs as independent subprocesses.
    stderr goes to per-job log files (a pipe would fill with sandbox warnings and block the child).
    A small warm-up job per (module, kind) compiles the numba cache before the parallel launch."""
    env = dict(os.environ); env.pop('PYTHONSAFEPATH', None); env['PYTHONPATH'] = os.getcwd()
    os.makedirs('jobs', exist_ok=True)
    if skip_existing: jobs = [j for j in jobs if not os.path.exists(j['out'])]
    if warm:
        seen = set()
        for j in jobs:
            key = (j['module'], j['inputs'], bool(j.get('plain')), bool(j.get('mfm')), bool(j.get('store')))
            if key in seen: continue
            seen.add(key); w = dict(j); w.update(N=10, R=1, out=os.path.join('jobs', 'warm.npz'))
            jf = os.path.join('jobs', 'warm.json'); json.dump(w, open(jf, 'w'))
            with open(os.path.join('jobs', 'warm.log'), 'w') as lf:
                rc = subprocess.call([sys.executable, 'mfcv/run.py', jf], env=env, stdout=lf, stderr=lf)
            if rc != 0: raise RuntimeError('warm-up failed, see jobs/warm.log')
    pending = list(jobs); running = []
    while pending or running:
        while pending and len(running) < nproc:
            j = pending.pop(0)
            base = os.path.join('jobs', os.path.basename(os.path.dirname(j['out'])) + '_' + os.path.basename(j['out']))
            json.dump(j, open(base + '.json', 'w'))
            lf = open(base + '.log', 'w')
            p = subprocess.Popen([sys.executable, 'mfcv/run.py', base + '.json'], env=env, stdout=lf, stderr=lf)
            running.append((p, j, lf, base))
        time.sleep(poll)
        still = []
        for p, j, lf, base in running:
            if p.poll() is None: still.append((p, j, lf, base))
            else:
                lf.close()
                if p.returncode != 0:
                    tail = open(base + '.log', encoding='latin1').read()[-3000:]
                    raise RuntimeError('job failed: ' + j['out'] + '\n' + tail)
        running = still

def load(paths, keys=('F','Y','Pt','M','D','Ft','wall')):
    out = {}
    for k in keys:
        arrs = [np.load(p)[k] for p in paths]
        out[k] = np.concatenate([a.reshape(1) if a.ndim == 0 else a for a in arrs]) if k != 'wall' else np.array([float(a) for a in arrs])
    return out
