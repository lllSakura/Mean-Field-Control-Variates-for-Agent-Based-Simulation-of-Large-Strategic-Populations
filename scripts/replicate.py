"""Reproduce every table, figure and in-text number of the paper.

Run from the repository root:
    python scripts/replicate.py all      --nproc 16
    python scripts/replicate.py prep     # mean-field solves, linear response, Hessians, simulator inputs (data/)
    python scripts/replicate.py sim      --nproc 16   # agent-based replications listed in scripts/jobs_manifest.json (raw/)
    python scripts/replicate.py agg      # variance-reduction factors, selection experiments (results/)
    python scripts/replicate.py timing   # single-core timing at N = 1,000 (results/timing.json)
    python scripts/replicate.py outputs  # tables, figures and values.tex (results/paper_outputs/)

The `outputs` stage needs only the files shipped in data/ and results/, so it runs in seconds.
The `sim` stage is the expensive one (634,000 replications; about 5-10 core-hours at the paper's timings).
Stages skip work whose output already exists; delete the corresponding files to force a rerun.
"""
import argparse, glob, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
ENV = dict(os.environ); ENV.pop('PYTHONSAFEPATH', None); ENV['PYTHONPATH'] = ROOT
NS = '100,316,1000,3162,10000,31623'


def py(*args):
    print('>>', ' '.join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, env=ENV)


def prep():
    py('mfcv/prep.py', 'braess', '6', 'braess_t6', '1', NS + ',100000')
    py('mfcv/prep.py', 'sioux', '0', 'sioux_t0', '0')
    py('mfcv/prep.py', 'siouxbpr', '0', 'siouxbpr_t0', '0')
    py('mfcv/prep.py', 'ride', '0', 'ride_t0', '1', NS)
    py('mfcv/prep.py', 'sir', '1', 'sir_t1', '1')
    py('mfcv/prep_eps.py', 'braess', '6', 'braess_t6', 'stop', '1,2,3,5,8,12,20,30')
    py('mfcv/prep_eps.py', 'braess', '6', 'braess_t6', 'mis', '0.8,0.9,0.95,1.05,1.1,1.2,1.5', 'b')
    py('mfcv/prep_design.py', 'braess', ','.join(str(i) for i in range(13)), 'bdes')
    py('mfcv/prep_design.py', 'sir', '0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,6', 'sdes')
    for prefix in ['bdes', 'sdes']:          # merge partial design files into one list sorted by theta
        recs = {}
        for f in glob.glob(f'data/{prefix}_design_*_*.json'):
            for r in json.load(open(f)): recs[r['theta']] = r
        if recs: json.dump([recs[k] for k in sorted(recs)], open(f'data/{prefix}_design_all.json', 'w'), indent=1)


def sim(nproc):
    sys.path.insert(0, ROOT)
    from mfcv import pool
    jobs = json.load(open('scripts/jobs_manifest.json'))
    for d in {os.path.dirname(j['out']) for j in jobs}: os.makedirs(d, exist_ok=True)
    pool.run_jobs(jobs, nproc=nproc, warm=True)


def agg():
    py('mfcv/agg_e1.py', 'braess_t6', NS + ',100000', '1')
    py('mfcv/agg_e1.py', 'sioux_t0', NS, '0')
    py('mfcv/agg_e1.py', 'siouxbpr_t0', '316,1000,3162,10000,31623', '0')
    py('mfcv/agg_e1.py', 'ride_t0', NS, '1')
    py('mfcv/agg_e1.py', 'sir_t1', NS, '1')
    py('mfcv/agg_e2_design.py', 'e2', 'braess_t6')
    py('mfcv/agg_e2_design.py', 'design', 'bdes', ','.join(str(i) for i in range(13)), '20,50,100,200,500,1000', 'data/bdes_design_all.json')
    py('mfcv/agg_e2_design.py', 'design', 'sdes', '0,0.5,1,1.5,2,2.5,3,3.5,4,4.5,5,6', '50,100,200,500,1000', 'data/sdes_design_all.json')


def timing():
    for tag, mod in [('braess_t6', 'mfcv.network'), ('sioux_t0', 'mfcv.network'), ('ride_t0', 'mfcv.ride'), ('sir_t1', 'mfcv.sir')]:
        py('mfcv/timing.py', tag, mod, '1000', '4', 'results/timing.json')


def outputs():
    os.makedirs('paper', exist_ok=True)              # extra_values.py writes paper/tab_cost_rows.tex
    py('mfcv/extra_values.py')
    out = 'results/paper_outputs'; os.makedirs(os.path.join(out, 'figs'), exist_ok=True)
    py('mfcv/make_outputs.py', out)
    if os.path.exists('paper/tab_cost_rows.tex'):
        os.replace('paper/tab_cost_rows.tex', os.path.join(out, 'tab_cost_rows.tex'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['all', 'prep', 'sim', 'agg', 'timing', 'outputs'])
    ap.add_argument('--nproc', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.stage in ('all', 'prep'): prep()
    if a.stage in ('all', 'sim'): sim(a.nproc)
    if a.stage in ('all', 'agg'): agg()
    if a.stage in ('all', 'timing'): timing()
    if a.stage in ('all', 'outputs'): outputs()
