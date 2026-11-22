"""Entry point in paper order: geometric Asian (1), then Ren-Tan (2)."""
from pathlib import Path
import argparse, subprocess, sys
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--experiment',choices=['1','2','all'],default='all')
p.add_argument('--stage',choices=['smoke','main','time'],default='smoke')
p.add_argument('--output-root',type=Path,default=ROOT/'reproduction')
p.add_argument('--dry-run',action='store_true')
args=p.parse_args()
if args.stage=='time' and args.experiment!='2':
    p.error('The time-budget study exists only for experiment 2; use --experiment 2.')
jobs=[]
if args.experiment in ['1','all']:
    jobs.append([sys.executable,str(ROOT/'experiment_1_geometric_asian/run.py'),
                 '--output-dir',str(args.output_root.resolve()/'experiment_1'/args.stage),
                 *(['--quick'] if args.stage=='smoke' else [])])
if args.experiment in ['2','all']:
    jobs.append([sys.executable,str(ROOT/'experiment_2_ren_tan/run.py'),
                 '--stage',args.stage,'--output-dir',str(args.output_root.resolve()/'experiment_2'/args.stage)])
for cmd in jobs:
    print(subprocess.list2cmdline(cmd),flush=True)
    if not args.dry_run:subprocess.run(cmd,check=True)
