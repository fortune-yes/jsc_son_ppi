"""Structural checks for the independent paper-based baseline implementations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from published_baselines import (PaperNRDE, PaperPDGM, PaperSigLSTM,
                                 signature_step, tensor_logsignature,
                                 zero_signature)
from run_published_baselines import Experiment, _native_loss
from types import SimpleNamespace
from solver import Config


class PublishedBaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_straight_line_logsignature_has_only_level_one(self):
        increment = torch.tensor([[0.2, -0.3, 0.7]], dtype=torch.float64)
        levels = signature_step(zero_signature(1, 3, 3, increment), increment)
        log = tensor_logsignature(levels)
        torch.testing.assert_close(log[:, :3], increment)
        torch.testing.assert_close(log[:, 3:], torch.zeros_like(log[:, 3:]),
                                   atol=1e-15, rtol=0)

    def test_two_dimensional_turn_has_antisymmetric_area(self):
        edge = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
        levels = zero_signature(1, 2, 2, edge)
        levels = signature_step(levels, edge)
        levels = signature_step(levels, torch.tensor([[0.0, 1.0]], dtype=edge.dtype))
        log = tensor_logsignature(levels)
        torch.testing.assert_close(log[0, 2:], torch.tensor([0., .5, -.5, 0.],
                                                              dtype=edge.dtype))

    def test_predictions_are_causal_and_differentiable(self):
        for model in (PaperPDGM(3, 8, 16),
                      PaperSigLSTM(3, 8, 16, depth=3, segment_length=3),
                      PaperNRDE(3, 8, 16, depth=2,
                                segment_length=3, ode_steps=2)):
            with self.subTest(method=type(model).__name__):
                torch.manual_seed(3)
                model = model.to(dtype=torch.float64)
                paths = torch.randn(2, 6, 3, dtype=torch.float64)
                whole = model(paths)
                for length in (1, 2, 4, 6):
                    torch.testing.assert_close(whole[:, :length], model(paths[:, :length]),
                                               atol=1e-12, rtol=1e-12)
                whole.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))

    def test_native_pricing_loss_rejects_nonlinear_ren_tan(self):
        with self.assertRaisesRegex(ValueError, "linear Asian"):
            Experiment(case="rt52", method="nrde", objective="orthogonal", seed=0).validate()
        with self.assertRaisesRegex(ValueError, "linear Asian"):
            Experiment(case="rt51", method="siglstm", objective="martingale", seed=0).validate()

    def test_selected_values_and_parameter_gradients_equal_full_forward(self):
        torch.manual_seed(17)
        for model in (PaperPDGM(3, 8, 16), PaperSigLSTM(3, 8, 16, 3, 3),
                      PaperNRDE(3, 8, 16, 3, 3, 2)):
            with self.subTest(method=type(model).__name__):
                model.double()
                paths = torch.randn(3, 8, 3, dtype=torch.float64)*0.2
                rows = torch.tensor([2, 0, 1, 2, 0, 2])
                columns = torch.tensor([7, 0, 3, 2, 6, 7])
                expected = model(paths)[rows, columns]
                expected.sum().backward()
                gradients = [p.grad.clone() for p in model.parameters()]
                model.zero_grad()
                actual = model.forward_selected(paths, rows, columns)
                actual.sum().backward()
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                for old, p in zip(gradients, model.parameters()):
                    torch.testing.assert_close(old, p.grad, atol=1e-10, rtol=1e-10)

    def test_native_martingale_uses_sum_of_coarse_increments(self):
        paths = torch.tensor([[[0., 1., 1.], [.25, 1.1, 1.], [.5, .9, 1.],
                               [.75, 1.2, 1.], [1., 1.3, 1.]]], dtype=torch.float64)
        ev = SimpleNamespace(c=Config(), mean=torch.zeros(3), std=torch.ones(3), ys=1.,
            values=lambda p, rows, cols, k, gen: p[rows, cols, 1])
        hedge = SimpleNamespace(forward_selected=lambda p, rows, cols: torch.zeros(len(rows)))
        config = Experiment(case="asian", method="nrde", objective="martingale",
                            seed=0, native_time_stride=2)
        loss = _native_loss(ev, hedge, paths, paths[:, -1, 1], config)
        discounted = paths[:, ::2, 1]*torch.exp(-.05*paths[:, ::2, 0])
        expected = (discounted[:, 1:]-discounted[:, :-1]).square().sum()
        torch.testing.assert_close(loss, expected)

    def test_contracted_nrde_field_matches_reference_values_and_gradients(self):
        torch.manual_seed(23)
        model = PaperNRDE(3, 8, 16, 3, 4, 2).double()
        initial = torch.randn(4,8,dtype=torch.float64)
        logs = torch.randn(4,39,dtype=torch.float64)*0.1
        reference = model._integrate_reference(initial, logs)
        reference.sum().backward()
        gradients = [p.grad.clone() for p in model.vector_field.parameters()]
        model.zero_grad()
        actual = model._integrate(initial, logs)
        actual.sum().backward()
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        for expected, parameter in zip(gradients, model.vector_field.parameters()):
            torch.testing.assert_close(parameter.grad, expected, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
