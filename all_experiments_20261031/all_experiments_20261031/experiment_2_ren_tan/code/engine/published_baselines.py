"""Paper-based PPDE baselines, separate from the inherited architecture probes.

PDGM follows Saporito--Zhang's previous-history LSTM/current-state feed-forward
factorization. Sig-LSTM uses signatures of successive path segments and an LSTM
cell. NRDE integrates a neural vector field against each segment's truncated
tensor log-signature. Full tensor coordinates avoid an optional Lie-basis package;
they are redundant but represent the same truncated log-signature.

These are independent, transparent PyTorch reimplementations, not copies of the
authors' software or claims of bitwise reproduction. The training driver labels
native and nonlinear-residual-adapted objectives separately.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor, nn


def _cat_product(a: Tensor, b: Tensor) -> Tensor:
    """Concatenation product of two homogeneous tensor levels."""
    return torch.einsum("bi,bj->bij", a, b).flatten(1)


def signature_step(levels: list[Tensor], increment: Tensor) -> list[Tensor]:
    """Chen product with the signature of a straight path increment."""
    depth = len(levels) - 1
    exponential = [increment.new_ones((len(increment), 1))]
    for k in range(1, depth + 1):
        exponential.append(_cat_product(exponential[-1], increment) / k)
    return [sum(_cat_product(levels[j], exponential[k-j])
                for j in range(k+1)) for k in range(depth+1)]


def zero_signature(batch: int, dim: int, depth: int, like: Tensor) -> list[Tensor]:
    return [like.new_ones((batch, 1))] + [like.new_zeros((batch, dim**k))
                                             for k in range(1, depth+1)]


def tensor_logsignature(levels: list[Tensor]) -> Tensor:
    """Truncated noncommutative log(S), using full tensor coordinates."""
    depth = len(levels) - 1
    batch = len(levels[0])
    dims = [x.shape[1] for x in levels]
    a = [levels[0].new_zeros((batch, 1))] + levels[1:]
    power = a
    log = [torch.zeros_like(x) for x in levels]
    for n in range(1, depth+1):
        for k in range(1, depth+1):
            log[k] = log[k] + ((-1)**(n+1)/n) * power[k]
        if n == depth:
            break
        power = [levels[0].new_zeros((batch, dims[0]))] + [
            sum((_cat_product(power[j], a[k-j]) for j in range(1, k)),
                levels[0].new_zeros((batch, dims[k])))
            for k in range(1, depth+1)
        ]
    return torch.cat(log[1:], dim=-1)


class PaperPDGM(nn.Module):
    """Previous-path LSTM and current-point feed-forward network, PDGM §3.2."""

    def __init__(self, input_dim: int = 3, hidden: int = 64, width: int = 64):
        super().__init__()
        self.history = nn.LSTM(input_dim, hidden, batch_first=True)
        self.current = nn.Sequential(
            nn.Linear(input_dim+hidden, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, path: Tensor) -> Tensor:
        batch, length, _ = path.shape
        if length == 1:
            previous = path.new_zeros((batch, 1, self.history.hidden_size))
        else:
            history, _ = self.history(path[:, :-1])
            previous = torch.cat((history.new_zeros((batch, 1, history.shape[-1])),
                                  history), dim=1)
        return self.current(torch.cat((path, previous), dim=-1)).squeeze(-1)

    def forward_selected(self, path: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
        limit = int(columns.max())
        if limit == 0:
            previous = path.new_zeros((len(rows), self.history.hidden_size))
        else:
            history, _ = self.history(path[:, :limit])
            history = torch.cat((history.new_zeros((len(path), 1, history.shape[-1])),
                                 history), dim=1)
            previous = history[rows, columns]
        return self.current(torch.cat((path[rows, columns], previous), -1)).squeeze(-1)


class PaperSigLSTM(nn.Module):
    """Segment-signature stream followed by LSTM, Sabate-Vidales et al. §4.

    Partial-segment signatures give a causal output at every fine-grid node;
    the recurrent state is committed only at segment boundaries. Initial-state
    layers retain absolute state information even for a singleton input.
    """

    def __init__(self, input_dim: int = 3, hidden: int = 32, width: int = 64,
                 depth: int = 4, segment_length: int = 4):
        super().__init__()
        if depth < 1 or segment_length < 1:
            raise ValueError("depth and segment_length must be positive")
        self.depth, self.segment_length = depth, segment_length
        self.initial_h = nn.Linear(input_dim, hidden)
        self.initial_c = nn.Linear(input_dim, hidden)
        self.cell = nn.LSTMCell(sum(input_dim**k for k in range(1, depth+1)), hidden)
        self.readout = nn.Sequential(nn.Linear(hidden, width), nn.Tanh(),
                                     nn.Linear(width, 1))

    def forward(self, path: Tensor) -> Tensor:
        batch, length, dim = path.shape
        committed_h = torch.tanh(self.initial_h(path[:, 0]))
        committed_c = torch.tanh(self.initial_c(path[:, 0]))
        result = [self.readout(committed_h).squeeze(-1)]
        levels = zero_signature(batch, dim, self.depth, path)
        for j in range(1, length):
            levels = signature_step(levels, path[:, j]-path[:, j-1])
            stream = torch.cat(levels[1:], dim=-1)
            current_h, current_c = self.cell(stream, (committed_h, committed_c))
            result.append(self.readout(current_h).squeeze(-1))
            if j % self.segment_length == 0:
                committed_h, committed_c = current_h, current_c
                levels = zero_signature(batch, dim, self.depth, path)
        return torch.stack(result, dim=1)

    def forward_selected(self, path: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
        batch, _, dim = path.shape
        h = torch.tanh(self.initial_h(path[:, 0]))
        c = torch.tanh(self.initial_c(path[:, 0]))
        levels = zero_signature(batch, dim, self.depth, path)
        outputs, positions = [], []
        for j in range(int(columns.max())+1):
            query = torch.nonzero(columns == j, as_tuple=True)[0]
            ids = rows[query]
            if j == 0:
                current = h[ids]
            else:
                levels = signature_step(levels, path[:, j]-path[:, j-1])
                if j % self.segment_length == 0:
                    h, c = self.cell(torch.cat(levels[1:], -1), (h, c))
                    current = h[ids]
                    levels = zero_signature(batch, dim, self.depth, path)
                elif len(query):
                    current, _ = self.cell(torch.cat([v[ids] for v in levels[1:]], -1),
                                           (h[ids], c[ids]))
            if len(query):
                outputs.append(self.readout(current).squeeze(-1))
                positions.append(query)
        return torch.cat(outputs)[torch.argsort(torch.cat(positions))]


class PaperNRDE(nn.Module):
    """Log-ODE neural RDE with segment log-signatures, Fang--Ni--Wu §4.1.

    Fixed-step RK4 evaluates the neural vector field on each segment. The
    segment's partial log-signature is integrated from its committed start to
    each fine-grid query. This gives causal all-prefix predictions.
    """

    def __init__(self, input_dim: int = 3, hidden: int = 32, width: int = 64,
                 depth: int = 3, segment_length: int = 4, ode_steps: int = 2):
        super().__init__()
        if min(depth, segment_length, ode_steps) < 1:
            raise ValueError("depth, segment_length and ode_steps must be positive")
        self.depth, self.segment_length, self.ode_steps = depth, segment_length, ode_steps
        self.hidden = hidden
        self.initial = nn.Linear(input_dim, hidden)
        self.vector_field = nn.Sequential(
            nn.Linear(hidden, width), nn.Tanh(),
            nn.Linear(width, hidden*sum(input_dim**k for k in range(1, depth+1))))
        self.readout = nn.Sequential(nn.Linear(hidden, width), nn.Tanh(),
                                     nn.Linear(width, 1))

    def _integrate_reference(self, initial: Tensor, logsignature: Tensor) -> Tensor:
        def field(z: Tensor) -> Tensor:
            matrix = self.vector_field(z).view(len(z), self.hidden, -1)
            return torch.bmm(matrix, logsignature.unsqueeze(-1)).squeeze(-1)
        z = initial
        step = 1.0/self.ode_steps
        for _ in range(self.ode_steps):
            k1 = field(z)
            k2 = field(z+0.5*step*k1)
            k3 = field(z+0.5*step*k2)
            k4 = field(z+step*k3)
            z = z + (step/6.0)*(k1+2*k2+2*k3+k4)
        return z

    def _integrate(self, initial: Tensor, logsignature: Tensor) -> Tensor:
        # Algebraic contraction: the log-signature is constant within each ODE
        # segment, so contract it into the last affine layer once per segment.
        # This avoids materializing h x logsignature_dim at every RK4 stage.
        first, last = self.vector_field[0], self.vector_field[2]
        effective = torch.einsum("hqw,bq->bhw",
            last.weight.view(self.hidden, -1, first.out_features), logsignature)
        bias = torch.einsum("hq,bq->bh", last.bias.view(self.hidden, -1), logsignature)
        def field(z):
            return torch.bmm(effective, torch.tanh(first(z)).unsqueeze(-1)).squeeze(-1)+bias
        z = initial
        step = 1.0/self.ode_steps
        for _ in range(self.ode_steps):
            k1 = field(z)
            k2 = field(z+0.5*step*k1)
            k3 = field(z+0.5*step*k2)
            k4 = field(z+step*k3)
            z = z+(step/6.0)*(k1+2*k2+2*k3+k4)
        return z

    def forward(self, path: Tensor) -> Tensor:
        batch, length, dim = path.shape
        committed = torch.tanh(self.initial(path[:, 0]))
        result = [self.readout(committed).squeeze(-1)]
        levels = zero_signature(batch, dim, self.depth, path)
        for j in range(1, length):
            levels = signature_step(levels, path[:, j]-path[:, j-1])
            current = self._integrate(committed, tensor_logsignature(levels))
            result.append(self.readout(current).squeeze(-1))
            if j % self.segment_length == 0:
                committed = current
                levels = zero_signature(batch, dim, self.depth, path)
        return torch.stack(result, dim=1)

    def forward_selected(self, path: Tensor, rows: Tensor, columns: Tensor) -> Tensor:
        batch, _, dim = path.shape
        committed = torch.tanh(self.initial(path[:, 0]))
        levels = zero_signature(batch, dim, self.depth, path)
        outputs, positions = [], []
        for j in range(int(columns.max())+1):
            query = torch.nonzero(columns == j, as_tuple=True)[0]
            ids = rows[query]
            if j == 0:
                current = committed[ids]
            else:
                levels = signature_step(levels, path[:, j]-path[:, j-1])
                if j % self.segment_length == 0:
                    committed = self._integrate(committed, tensor_logsignature(levels))
                    current = committed[ids]
                    levels = zero_signature(batch, dim, self.depth, path)
                elif len(query):
                    current = self._integrate(committed[ids],
                                              tensor_logsignature([v[ids] for v in levels]))
            if len(query):
                outputs.append(self.readout(current).squeeze(-1))
                positions.append(query)
        return torch.cat(outputs)[torch.argsort(torch.cat(positions))]


def build_paper_model(method: str, *, input_dim: int = 3, hidden: int = 32,
                      width: int = 64, depth: int | None = None,
                      segment_length: int = 4, ode_steps: int = 2) -> nn.Module:
    if method == "pdgm":
        return PaperPDGM(input_dim, hidden, width)
    if method == "siglstm":
        return PaperSigLSTM(input_dim, hidden, width, depth or 4, segment_length)
    if method == "nrde":
        return PaperNRDE(input_dim, hidden, width, depth or 3,
                         segment_length, ode_steps)
    raise ValueError(f"unknown paper method: {method}")
