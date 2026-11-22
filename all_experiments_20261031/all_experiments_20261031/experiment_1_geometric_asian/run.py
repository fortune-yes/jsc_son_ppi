"""Experiment 1: the supplied supervised Asian source, with one CPU thread by default.

The source's model/training math is unchanged. --quick runs a two-epoch check;
omit --quick for its paper-sized protocol. Existing output directories are
protected against overwriting. Historical PDF metrics are separate from new runs.
"""
from pathlib import Path
import argparse, sys, json, hashlib
import torch
import geometric_asian_four_methods as experiment

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--threads',type=int,default=1)
    control,rest=parser.parse_known_args()
    if control.threads<1:raise ValueError('threads must be positive')
    torch.set_num_threads(control.threads)
    args=experiment.build_argument_parser().parse_args(rest)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f'Choose a new --output-dir: {args.output_dir}')
    sys.argv=[sys.argv[0],*rest]
    result=experiment.main()
    result['reordered_experiment_number']=1
    result['source_status']='New run of supplied source; not the historical PDF table'
    result['threads']=control.threads
    result['source_sha256']={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                             for n in ['common.py','geometric_asian_four_methods.py']}
    (args.output_dir/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__':main()
