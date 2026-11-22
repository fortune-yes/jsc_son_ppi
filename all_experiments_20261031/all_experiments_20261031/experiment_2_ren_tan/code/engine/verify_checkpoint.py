"""Recreate the test split and verify a saved checkpoint against saved predictions."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from diagnostics import load_evaluator
from problems import make_splits
from solver import rng,write_json


def verify(folder):
    folder=Path(folder);ev,c=load_evaluator(folder/"checkpoint.pt")
    paths=make_splits(c.case,(c.train_size,c.validation_size,c.test_size),c.steps,c.data_seed)["test"]
    gen=rng(c,c.data_seed+92001);pieces=[]
    with torch.no_grad():
        for offset in range(0,len(paths),c.batch):
            pieces.append(ev.all_values(ev.tensor(paths[offset:offset+c.batch]),c.k_test,gen).cpu().numpy())
    prediction=np.concatenate(pieces)
    saved=np.load(folder/"predictions.npz")["predictions"]
    maximum=float(np.max(abs(prediction-saved)))
    output=dict(maximum_absolute_prediction_difference=maximum,
        bitwise_equal=bool(np.array_equal(prediction,saved)),
        test_data_sha256=hashlib.sha256(paths.tobytes()).hexdigest(),
        evaluation_seed=c.data_seed+92001,k=c.k_test)
    write_json(folder/"checkpoint_verification.json",output)
    print(output)
    if not np.allclose(prediction,saved,atol=1e-9,rtol=1e-7):
        raise RuntimeError("Saved predictions could not be reproduced")
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);verify(p.parse_args().folder)
