import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_published_baselines as runner
import run_serial_budget_suite as serial
from benchmark_affinity import choose_cpu
from asian_control_variate import conditional_paths
from problems import sample_paths


class DeliveryTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_timing_prefers_performance_core_within_allowed_affinity(self):
        cores=[dict(group=0,efficiency_class=1,logical_cpus=[0,1]),
               dict(group=0,efficiency_class=1,logical_cpus=[2,3]),
               dict(group=0,efficiency_class=0,logical_cpus=[4])]
        self.assertEqual(choose_cpu(cores,31),(2,1))
        self.assertEqual(choose_cpu(cores,18),(1,1))

    def test_timed_restart_preserves_interrupted_state_and_completed_runs(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            run=root/'results/walltime_final/asian/example/seed_0'
            run.mkdir(parents=True)
            (run/'training_state.pt').write_bytes(b'interrupted state')
            with patch.object(serial,'ROOT',root):
                serial.archive_interrupted_timed_run(run)
                self.assertFalse(run.exists())
                archived=list((root/'results/interrupted_timing').rglob('training_state.pt'))
                self.assertEqual(len(archived),1)
                self.assertEqual(archived[0].read_bytes(),b'interrupted state')
                run.mkdir(parents=True)
                (run/'result.json').write_text('{}')
                serial.archive_interrupted_timed_run(run)
                self.assertTrue((run/'result.json').exists())

    def test_conditional_geometric_integral_moments_and_prefix(self):
        prefix=sample_paths('asian',1,8,np.random.default_rng(4))[0,:5]
        paths=conditional_paths(prefix,16384,8,np.random.default_rng(8432))
        np.testing.assert_array_equal(paths[:,:5],np.broadcast_to(prefix,(len(paths),5,3)))
        t,s,a=prefix[-1];remaining=1-t
        integral=np.log(paths[:,-1,2])
        expected=t*np.log(a)+remaining*np.log(s)+(.05-.5*.2**2)*remaining**2/2
        variance=.2**2*remaining**3/3
        self.assertLess(abs(integral.mean()-expected),5*np.sqrt(variance/len(paths)))
        self.assertLess(abs(integral.var()/variance-1),.04)

    def test_interrupted_training_replays_identically(self):
        config=runner.Experiment(case='asian',method='siglstm',objective='orthogonal',
            seed=4,profile='test',steps=4,train_size=16,validation_size=8,test_size=8,
            batch=4,updates=4,validate_every=2,validation_paths=4,residual_paths=2,
            hidden=4,width=8,signature_depth=2,segment_length=2,reference_steps=400)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            runner.run_one(config,root/'clean')
            original=runner._validation_loss
            calls=0
            def fail_on_second(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2:raise RuntimeError('simulated interruption')
                return original(*args,**kwargs)
            with patch.object(runner,'_validation_loss',side_effect=fail_on_second):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    runner.run_one(config,root/'resumed')
            runner.run_one(config,root/'resumed')
            with np.load(root/'clean/predictions.npz') as a,np.load(root/'resumed/predictions.npz') as b:
                np.testing.assert_array_equal(a['predictions'],b['predictions'])


if __name__=='__main__':unittest.main()
