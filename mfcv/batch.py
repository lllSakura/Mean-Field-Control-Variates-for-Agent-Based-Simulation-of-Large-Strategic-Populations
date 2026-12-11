
import sys, os, json
sys.path.insert(0, os.getcwd())
from mfcv import pool as PL
jobs = json.load(open(sys.argv[1])); nproc = int(sys.argv[2])
PL.run_jobs(jobs, nproc=nproc)
open(sys.argv[1] + '.done', 'w').write('ok')
