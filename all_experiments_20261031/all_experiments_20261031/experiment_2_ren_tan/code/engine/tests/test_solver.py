import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import numpy as np
import torch
from common import fit_standardization, count_parameters
from solver import Config, make_model, selected_values, Evaluator, rng
from problems import sample_paths, terminal_values, reference_values, residual_from_derivatives
from residual_operators import ren_tan_source_torch, exact_ren_tan_stencil_residual, asian_stencil_paths
import ren_tan_robust_utility_common as robust


class ScientificTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.c=Config(latent=8,width=16,steps=8)

    def test_selected_outputs_equal_original_with_explicit_noise(self):
        torch.manual_seed(17)
        m=make_model(self.c)
        p=torch.randn(3,5,3,dtype=torch.float64)
        noise=torch.randn(2,2,3,5,4,dtype=torch.float64)
        full=m(p,2,branch_noise=noise)
        rows=torch.tensor([0,1,2]);cols=torch.tensor([2,4,3])
        actual=selected_values(m,p,rows,cols,2,noise=noise[:,:,rows,cols])
        torch.testing.assert_close(actual,full[rows,cols],rtol=1e-12,atol=1e-12)

    def test_matched_parameters_active_and_deterministic(self):
        full=make_model(self.c)
        m=make_model(replace(self.c,variant="matched_deterministic_branch"))
        self.assertEqual(count_parameters(m),count_parameters(full))
        x=torch.randn(4,5,3,dtype=torch.float64)
        a=m(x,1);b=m(x,3)
        torch.testing.assert_close(a,b)
        a.square().mean().backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.diffusion.parameters()),0)

    def test_manufactured_equation_in_all_sign_regions(self):
        x=torch.linspace(-7,7,100,dtype=torch.float64)
        y=torch.linspace(2,-3,100,dtype=torch.float64)
        q=x+y
        r=residual_from_derivatives("rt51",torch.stack((x*0,x,y),1),
             torch.cos(q),-x*torch.sin(q),-torch.sin(q),-torch.cos(q))
        self.assertLess(float(r.abs().max()),1e-12)

    def test_manufactured_stencil_refines(self):
        x=np.linspace(-.8,.8,100);y=x**2
        errors=[np.linalg.norm(exact_ren_tan_stencil_residual(x,y,h,h)) for h in (.1,.05,.025)]
        self.assertGreater(errors[0],1.8*errors[1]);self.assertGreater(errors[1],1.8*errors[2])

    def test_hamiltonian_endpoints_equal_dense_volatility_max(self):
        z=np.linspace(-20,20,201);gamma=np.linspace(8,-8,201)
        dense=np.max(np.stack([.5*a*gamma-robust.generator_numpy(z,a)
                              for a in np.linspace(.04,.09,501)]),axis=0)
        np.testing.assert_allclose(robust.hamiltonian_numpy(z,gamma),dense,atol=1e-12)

    def test_asian_exact_formula_satisfies_stencil_away_from_expiry(self):
        p=sample_paths("asian",32,20,np.random.default_rng(19))[:,:11]
        p=torch.tensor(p,dtype=torch.float64)
        errors=[]
        def value(state):
            a=state.numpy();t=a[:,0:1];s=a[:,1:2];g=a[:,2:3]
            from geometric_asian_four_methods import conditional_geometric_asian_price
            return torch.tensor(conditional_geometric_asian_price(t,s,t*np.log(g),number_of_steps=20)[:,0])
        for h in (.02,.01,.005):
            flat,plus,minus=asian_stencil_paths(p,h,.001)
            u=value(p[:,-1]);f=value(flat[:,-1]);a=value(plus[:,-2]);b=value(minus[:,-2])
            r=residual_from_derivatives("asian",p[:,-1],u,(f-u)/h,(a-b)/.002,(a-2*u+b)/1e-6)
            errors.append(float(r.square().mean().sqrt()))
        self.assertLess(errors[-1],errors[0]*.4)

    def test_exact_brownian_area_variance(self):
        p=sample_paths("rt51",50000,4,np.random.default_rng(0))
        self.assertAlmostEqual(float(np.var(p[:,-1,2])),.04/3,delta=.0003)
        self.assertAlmostEqual(float(np.cov(p[:,-1,1],p[:,-1,2])[0,1]),.04/2,delta=.0004)

    def test_rt52_rt53_identical_data(self):
        a=sample_paths("rt52",20,10,np.random.default_rng(5))
        b=sample_paths("rt53",20,10,np.random.default_rng(5))
        np.testing.assert_array_equal(a,b)

    def test_rt53_horizontal_and_transport_against_polynomial(self):
        c=replace(self.c,case="rt53")
        p=sample_paths(c.case,4,c.steps,np.random.default_rng(1))
        stats=fit_standardization(p,terminal_values(c.case,p)[:,None])
        ev=Evaluator(make_model(c),c,stats)
        # v=t+x^2+y^2: v_t=1, v_x=2x, v_xx=2, v_y=2y.
        def poly(paths,rows,columns,k,generator,noise=None):
            q=paths[rows,columns];return q[:,0]+q[:,1]**2+q[:,2]**2
        ev.values=poly
        prefix=ev.tensor(p[:,:5]);end=prefix[:,-1]
        actual=ev.residual(prefix,1,rng(c,2))
        expected=-1-end[:,1]*2*end[:,2]-robust.hamiltonian_torch(2*end[:,1],torch.full_like(end[:,1],2))
        torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)

    def test_noise_stream_advances_and_validation_reproducible(self):
        c=self.c;p=sample_paths(c.case,4,c.steps,np.random.default_rng(1))
        ev=Evaluator(make_model(c),c,fit_standardization(p,terminal_values(c.case,p)[:,None]))
        gen=rng(c,8);a=ev.paired_noise(4,4,2,gen);b=ev.paired_noise(4,4,2,gen)
        self.assertFalse(torch.equal(a,b))
        torch.testing.assert_close(a,ev.paired_noise(4,4,2,rng(c,8)))
        torch.testing.assert_close(a[:,:,:4],a[:,:,4:8])

    def test_reference_labels_not_read_during_gradient_training(self):
        from solver import run
        c=replace(self.c,updates=2,validate_every=1,train_size=16,validation_size=8,
            test_size=8,batch=8,validation_paths=4,residual_paths=4,k_test=2,k_residual=1,stage="smoke")
        original=reference_values
        calls=[]
        def audited(*args,**kwargs):
            self.assertFalse(torch.is_grad_enabled(),"Reference accessed outside post-training no-grad evaluation")
            calls.append(True)
            return original(*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            with patch("solver.reference_values",side_effect=audited):
                result=run(c,Path(directory))
            self.assertEqual(len(calls),1)
            self.assertFalse(result["interior_labels_used"])
            # Public checkpoint loader can exactly reproduce a fixed-noise prediction.
            from diagnostics import load_evaluator
            ev,loaded=load_evaluator(Path(directory)/"checkpoint.pt")
            paths=ev.tensor(sample_paths(c.case,3,c.steps,np.random.default_rng(2)))
            with torch.no_grad():
                a=ev.all_values(paths,2,rng(c,7));b=ev.all_values(paths,2,rng(c,7))
            torch.testing.assert_close(a,b,rtol=0,atol=0)


if __name__=="__main__":unittest.main()
