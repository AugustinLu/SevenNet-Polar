"""Opt-in: chunked radial weights for the fused convolution on the Apple GPU.

A force call keeps the per-edge tensor-product weights w = radial_nn(basis), shape E
x nw, for its backward pass: two thirds of what it keeps for SevenNet-PM-S and
7net-0, four fifths for SevenNet-PM-M, plus the hidden layers of the radial network
(E x 64 each). With SEVENN_MPS_RADIAL_CHUNK set, the convolution runs over chunks of
edges and keeps only the radial basis (E x 8): per chunk the whole radial network
gives w_c and the fused kernel runs in forward; in backward the network runs again on
the chunk, the adjoint kernels run, and dL/dw_c goes back through the network to the
basis (dL/dW of each layer only when the backward pass uses it).
ChunkedConvolution.whole_network = False recomputes only the last radial layer
instead: h (E x 64, the last hidden layer) is kept and w_c = h_c W. Radial networks
the whole-network path does not know use that mode.

M5 Pro, force calls (energy, forces, stress) with chunks of 32,769 edges, against the
usual path: peak memory allocated 74-87% lower and peak GPU pool 48-80% lower
(SevenNet-PM-S 4,116 atoms, SevenNet-PM-M 1,500, 7net-0 8,748, 7net-l3i5 4,116,
7net-omni 1,500); against the last-layer mode 12-65% less allocated, the same time.
Forces equal to 1.4e-6 to 7.4e-6 eV/A. 7-46% more time per call while memory is
plentiful (most for 7net-0), faster once the unchunked call presses against memory
(SevenNet-PM-M at 2,592 atoms: 614 against 907 ms).

The same scheme for SevenNet on NVIDIA GPUs (FlashTP-based kernels, training
included) is LeChunk: https://github.com/AugustinLu/lechunk,
doi:10.5281/zenodo.24716175.

SEVENN_MPS_RADIAL_CHUNK: unset, '', '0' or 'off': off (default). 'on': chunks of
32,769 edges, the smallest that keep the radial products on the Metal 4 matrix kernel
(radial.py). A number: chunks of that many edges. Graphs with at most one chunk of
edges run the usual path.
'auto': decided by memory, not by edge count. Each call has a budget,
SEVENN_MPS_RADIAL_KEEP (default 0.1) times torch.mps.recommended_max_memory(), times
PYTORCH_MPS_HIGH_WATERMARK_RATIO when that is set below 1. Convolutions run the usual
path, in order, while the radial tensors they keep (4 E (nw + 2 x the hidden widths)
bytes over all edges, pad edges included) fit in what is left of the budget and the
graph fits the kernels' 32-bit indices; every other convolution is chunked, also when
its edges fit in one chunk, with chunks of at most 32,769 edges whose radial tensors
fit in the chunk budget, SEVENN_MPS_RADIAL_CHUNK_BUDGET (default 0.05) times the same
memory (at least 8,192 edges). The two are separate so that a larger keep budget
(faster mid-size systems) does not also enlarge the chunks (which costs the largest
system on small Macs). Without autograd (torch.no_grad) nothing is kept: a
convolution then runs the usual path when its radial tensors fit in the whole keep
budget.
The budget is a heuristic for the radial tensors, not a bound on peak memory: node
features, spherical harmonics, backward work space, other models and other processes
are not counted. It is kept on the call's edge_index tensor, reset by the first
chunked convolution of each model call, and counts the radial tensors of that call
only: a backward pass still pending from an earlier call is not counted (the
calculators, MD and optimizers finish each call's backward before the next call).
Since chunked convolutions give first derivatives only, with 'auto' create_graph
raises only for graphs large enough to be chunked.
Scope: eval mode, first derivatives (energy, forces, stress, and the Polar heads).
Train mode keeps the usual path; create_graph raises. The same split also works on
e3nn's FullyConnectedNet when the radial kernels are off.
"""

import os
import warnings
from typing import List, Optional, Tuple

import torch
from e3nn.nn import FullyConnectedNet

from sevenn.nn.radial_table import RadialTable

from .kernels import EdgeCsr, _uvu_adj_x, _uvu_adj_yw, _uvu_fwd
from .modules import FusedConvolution
from .radial import (
    FusedRadial,
    _grad_node,
    _Silu,
    _SiluD1,
    _will_run,
    matmul,
    radial_consts,
)

ENV = 'SEVENN_MPS_RADIAL_CHUNK'
KEEP_ENV = 'SEVENN_MPS_RADIAL_KEEP'
CHUNK_BUDGET_ENV = 'SEVENN_MPS_RADIAL_CHUNK_BUDGET'
DEFAULT_CHUNK = (
    32769  # above 32,768 rows: the radial products stay on the Metal 4 kernel
)
AUTO = -1  # chunk_from_env() for 'auto'
DEFAULT_KEEP = (
    0.1  # chosen from 0.05 to 0.4, measured on an M5 Pro (48 GB) and an M2 (8 GB)
)
DEFAULT_CHUNK_BUDGET = 0.05
# smaller chunks cost several times the time
MIN_AUTO_CHUNK = 8192


def chunk_from_env() -> int:
    """Chunk size in edges from SEVENN_MPS_RADIAL_CHUNK, or 0 (off). Other values are
    an error."""
    v = os.environ.get(ENV, '').strip().lower()
    if v in ('', '0', 'off'):
        return 0
    if v == 'on':
        return DEFAULT_CHUNK
    if v == 'auto':
        return AUTO
    try:
        n = int(v)
    except ValueError:
        n = -1
    if n < 1:
        raise ValueError(
            f"{ENV}={os.environ[ENV]!r}: expected 'on', 'auto', 'off' or a number "
            'of edges'
        )
    return n


def _fraction(env: str, default: float) -> float:
    """A fraction in [0, 1] from the environment, or the default. Other values are an
    error."""
    v = os.environ.get(env, '').strip()
    try:
        f = float(v) if v else default
    except ValueError:
        f = -1.0
    if not 0.0 <= f <= 1.0:
        raise ValueError(
            f'{env}={v!r}: expected a fraction of the GPU memory between 0 and 1'
        )
    return f


def keep_fraction() -> float:
    """SEVENN_MPS_RADIAL_KEEP: share of the GPU memory a call may keep in unchunked
    radial tensors."""
    return _fraction(KEEP_ENV, DEFAULT_KEEP)


def chunk_fraction() -> float:
    """SEVENN_MPS_RADIAL_CHUNK_BUDGET: share of the GPU memory for the radial tensors
    of one chunk."""
    return _fraction(CHUNK_BUDGET_ENV, DEFAULT_CHUNK_BUDGET)


def _watermark() -> float:
    """PYTORCH_MPS_HIGH_WATERMARK_RATIO when set between 0 and 1 (PyTorch's cap on
    its MPS pool), else 1."""
    try:
        r = float(os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO', ''))
    except ValueError:
        return 1.0
    return r if 0.0 < r < 1.0 else 1.0


def keep_budget() -> int:
    """Bytes of radial tensors a call may keep unchunked in 'auto' mode."""
    return int(keep_fraction() * _watermark() * torch.mps.recommended_max_memory())


def chunk_budget() -> int:
    """Bytes of radial tensors of one chunk in 'auto' mode."""
    return int(chunk_fraction() * _watermark() * torch.mps.recommended_max_memory())


def radial_split(net, basis) -> Tuple[torch.Tensor, torch.Tensor]:
    """h (E x hidden) and W (hidden x nw) with radial_net(basis) = h @ W."""
    layers = list(net.children())
    if isinstance(net, FusedRadial):
        if '_consts' not in net.__dict__:
            net._build()
        if len(layers) != len(net._consts):
            raise NotImplementedError('radial network with unexpected layers')
        x = basis
        for layer, (k, c) in zip(layers[:-1], net._consts[:-1]):
            x = matmul(x, layer.weight / k)
            if c is not None:
                x = _Silu.apply(x, c)
        k, c = net._consts[-1]
        if c is not None:
            raise NotImplementedError('last radial layer with an activation')
        return x, layers[-1].weight / k
    # e3nn FullyConnectedNet: the last layer has no activation, w = weight /
    # sqrt(h_in var_in / var_out)
    x = basis
    for layer in layers[:-1]:
        x = layer(x)
    last = layers[-1]
    if last.act is not None:
        raise NotImplementedError('last radial layer with an activation')
    return x, last.weight / (last.h_in * last.var_in / last.var_out) ** 0.5


class _ChunkedUvu(torch.autograd.Function):
    """sum over chunks c of F(x, y_c, h_c W), F the fused convolution. Keeps x, y, h
    and W."""

    @staticmethod
    def forward(ctx, x, y, h, W, K, plans: List, W_node):
        ctx.save_for_backward(x, y, h, W)
        ctx.K, ctx.plans, ctx.W_node = K, plans, W_node
        out = None
        for a, b, p in plans:
            o = _uvu_fwd(x, y[a:b], matmul(h[a:b], W), K, p)
            out = o if out is None else out.add_(o)
        return out

    @staticmethod
    def backward(ctx, obar):
        if torch.is_grad_enabled():
            raise RuntimeError(
                f'chunked radial weights ({ENV}) give first derivatives only '
                '(create_graph). Second derivatives need train mode '
                '(model.train()), which does not chunk'
            )
        x, y, h, W = ctx.saved_tensors
        K, n = ctx.K, ctx.needs_input_grad
        obar = obar.contiguous()
        want_W = n[3] and _will_run(ctx.W_node)
        xbar = torch.zeros_like(x) if n[0] else None
        ybar = torch.zeros_like(y) if n[1] else None
        hbar = torch.zeros_like(h) if n[2] else None
        Wbar = torch.zeros_like(W) if want_W else None
        Wt = W.t().contiguous()
        for a, b, p in ctx.plans:
            h_c = h[a:b]
            w_c = matmul(h_c, W)
            if n[0]:
                xbar.add_(_uvu_adj_x(obar, y[a:b], w_c, K, p))
            if n[1] or n[2] or want_W:
                ybar_c, wbar_c = _uvu_adj_yw(obar, x, y[a:b], w_c, K, p)
                if n[1]:
                    ybar[a:b] = ybar_c
                if n[2]:
                    hbar[a:b] = matmul(wbar_c, Wt)
                if want_W:
                    Wbar.add_(h_c.t() @ wbar_c)
        return xbar, ybar, hbar, Wbar, None, None, None


def radial_layers(net) -> Optional[Tuple[List[torch.Tensor], List[Optional[float]]]]:
    """Scaled weight matrices W_i and activation scales c_i of a radial network, with
    layer i: z = x @ W_i, then x = c_i silu(z) (or x = z where c_i is None). None if
    the network has another activation."""
    try:
        consts = net._consts if '_consts' in net.__dict__ else radial_consts(net)
    except NotImplementedError:
        return None
    layers = list(net.children())
    if len(layers) != len(consts) or consts[-1][1] is not None:
        return None
    return [layer.weight / k for layer, (k, _) in zip(layers, consts)], [
        c for _, c in consts
    ]


def _mlp(basis, Ws, cs, keep: bool):
    """The radial network on one chunk; with keep, also the layer inputs and
    pre-activations."""
    acts, zs, x = [basis], [], basis
    for W, c in zip(Ws, cs):
        z = matmul(x, W)
        x = z if c is None else _Silu.apply(z, c)
        if keep:
            zs.append(z)
            acts.append(x)
    return (x, acts, zs) if keep else x


class _ChunkedUvuNet(torch.autograd.Function):
    """sum over chunks c of F(x, y_c, MLP(basis_c)): the whole radial network runs
    per chunk, in forward and again in backward, so only the radial basis (E x 8 for
    SevenNet) is kept per edge. First derivatives only."""

    @staticmethod
    def forward(ctx, x, y, basis, K, plans: List, cs: List, nodes: List, *Ws):
        ctx.save_for_backward(x, y, basis, *Ws)
        ctx.K, ctx.plans, ctx.cs, ctx.nodes = K, plans, cs, nodes
        out = None
        for a, b, p in plans:
            o = _uvu_fwd(x, y[a:b], _mlp(basis[a:b], Ws, cs, False), K, p)
            out = o if out is None else out.add_(o)
        return out

    @staticmethod
    def backward(ctx, obar):
        if torch.is_grad_enabled():
            raise RuntimeError(
                f'chunked radial weights ({ENV}) give first derivatives only '
                '(create_graph). Second derivatives need train mode '
                '(model.train()), which does not chunk'
            )
        x, y, basis, *Ws = ctx.saved_tensors
        K, cs, n = ctx.K, ctx.cs, ctx.needs_input_grad
        obar = obar.contiguous()
        want = [n[7 + i] and _will_run(ctx.nodes[i]) for i in range(len(Ws))]
        need_w = n[2] or any(want)
        xbar = torch.zeros_like(x) if n[0] else None
        ybar = torch.zeros_like(y) if n[1] else None
        bbar = torch.zeros_like(basis) if n[2] else None
        Wbar = [torch.zeros_like(W) if w else None for W, w in zip(Ws, want)]
        Wt = [W.t().contiguous() for W in Ws]
        for a, b, p in ctx.plans:
            w_c, acts, zs = _mlp(basis[a:b], Ws, cs, True)
            if n[0]:
                xbar.add_(_uvu_adj_x(obar, y[a:b], w_c, K, p))
            if not (n[1] or need_w):
                continue
            ybar_c, g = _uvu_adj_yw(obar, x, y[a:b], w_c, K, p)
            if n[1]:
                ybar[a:b] = ybar_c
            if not need_w:
                continue
            for i in range(
                len(Ws) - 1, -1, -1
            ):  # back through the radial network, g = dL/d(output of layer i)
                if cs[i] is not None:
                    g = _SiluD1.apply(g, zs[i], cs[i])  # dL/dz_i = c_i silu'(z_i) g
                if want[i]:
                    Wbar[i].add_(acts[i].t() @ g)
                if i > 0 or n[2]:
                    g = matmul(g, Wt[i])
            if n[2]:
                bbar[a:b] = g
        return (xbar, ybar, bbar, None, None, None, None, *Wbar)


# 'auto' mode: the budget of a call, on its edge_index tensor (reset by the first
# chunked convolution of each call)
_BUDGET_ATTR = '_mps_chunk_budget'


def _chunk_plans(
    edge_idx, csr: EdgeCsr, num_nodes: int, num_real: int, chunk: int, K
) -> List:
    """The EdgeCsr of each chunk of the real edges, kept in the cache of csr (the
    graph's EdgeCsr): shared by the convolutions of a call, and by nothing else."""
    # checked for every convolution (its K), also when the plans of this chunk size
    # are cached
    if num_nodes * max(K.nx, K.nout) >= 2**31:
        raise RuntimeError(
            'graph too large for the fused kernels (32-bit indices); '
            'SEVENN_DISABLE_MPS=1 runs the reference e3nn code'
        )
    if min(chunk, num_real) * max(K.yrows * K.ny, K.nw) >= 2**31:
        raise RuntimeError(
            'graph too large for the fused kernels (32-bit indices), use a smaller '
            'chunk'
        )
    key = ('chunks', chunk, num_real)
    plans = csr.cache.get(key)
    if plans is None:
        plans = [
            (
                a,
                min(num_real, a + chunk),
                EdgeCsr(
                    edge_idx[:, a : min(num_real, a + chunk)], num_nodes
                ).kernel_args(),
            )
            for a in range(0, num_real, chunk)
        ]
        csr.cache[key] = plans
    return plans


def _bytes_per_edge(net) -> int:
    """Radial tensors the usual path keeps per edge: the output and, per hidden
    layer, its pre-activation and its activation (the next layer's input)."""
    widths = [layer.weight.shape[1] for layer in net.children()]
    return 4 * (widths[-1] + 2 * sum(widths[:-1]))


class ChunkedConvolution(FusedConvolution):
    """FusedConvolution with chunked radial weights in eval mode (see the module
    docstring)."""

    radial_chunk = DEFAULT_CHUNK
    # False: only the last radial layer per chunk (keeps the last hidden layer per
    # edge)
    whole_network = True
    # 'auto': chunked only when the call's keep budget is used up (see the module
    # docstring)
    auto = False
    first = False  # first chunked convolution of the model: resets the budget

    def forward(self, data):
        x = data[self.key_x]
        if (
            self.training
            or x.device.type != 'mps'
            or torch.is_autocast_enabled('mps')
            or x.dtype != torch.float32
            or data[self.key_filter].dtype != torch.float32
            or data[self.key_weight_input].dtype != torch.float32
        ):
            return FusedConvolution.forward(self, data)
        edge_idx = data[self.key_edge_idx]
        plan = self._plan.get(edge_idx, x.shape[0])
        chunk = self.radial_chunk
        if self.auto:
            # before any early return, so that every call starts with a full budget;
            # kept on the call's edge tensor, which no other call uses or replaces
            budget = getattr(edge_idx, _BUDGET_ATTR, None)
            if self.first or budget is None:
                budget = {'total': keep_budget(), 'chunk': chunk_budget()}
                budget['left'] = budget['total']
                setattr(edge_idx, _BUDGET_ATTR, budget)
            if plan.num_real == 0:
                return FusedConvolution.forward(self, data)
            K = self._kernels
            per_edge = _bytes_per_edge(self.weight_nn)
            kept = per_edge * int(
                plan.num_edges
            )  # the usual path runs the radial network on the pad edges too
            fits = int(plan.num_edges) * max(K.yrows * K.ny, K.nw) < 2**31
            if (
                not torch.is_grad_enabled()
            ):  # nothing is kept: only the transient radial tensors count
                if fits and kept <= budget['total']:
                    return FusedConvolution.forward(self, data)
            elif fits and kept <= budget['left']:
                budget['left'] -= kept
                return FusedConvolution.forward(self, data)
            chunk = min(
                DEFAULT_CHUNK, max(MIN_AUTO_CHUNK, budget['chunk'] // per_edge)
            )
        elif plan.num_real <= chunk:
            return FusedConvolution.forward(self, data)
        plans = _chunk_plans(
            edge_idx, plan, x.shape[0], int(plan.num_real), chunk, self._kernels
        )
        spec = radial_layers(self.weight_nn) if self.whole_network else None
        if (
            spec is not None
        ):  # whole radial network per chunk: only the basis is kept per edge
            Ws, cs = spec
            out = _ChunkedUvuNet.apply(
                x,
                data[self.key_filter],
                data[self.key_weight_input],
                self._kernels,
                plans,
                cs,
                [_grad_node(W) for W in Ws],
                *Ws,
            )
        else:  # last layer per chunk: the last hidden layer is kept per edge
            h, W = radial_split(self.weight_nn, data[self.key_weight_input])
            out = _ChunkedUvu.apply(
                x, data[self.key_filter], h, W, self._kernels, plans, _grad_node(W)
            )
        if not getattr(self, 'denominator_folded', False):
            out = out.div(self.denominator)
        data[self.key_x] = out
        return data


def chunk_convolutions(model, chunk: int) -> int:
    """Switch the fused convolutions of an enabled model to chunked radial weights
    (chunk edges per chunk); returns how many. sevenn.mps.modules.disable() restores
    them like any fused convolution."""
    if chunk == AUTO:
        # an invalid SEVENN_MPS_RADIAL_KEEP or _CHUNK_BUDGET fails here, not at the
        # first call
        keep_fraction()
        chunk_fraction()
    n = 0
    for m in model.modules():
        if type(m) is FusedConvolution:
            if isinstance(m.weight_nn, RadialTable):  # a table: nothing to chunk
                continue
            if not isinstance(m.weight_nn, (FusedRadial, FullyConnectedNet)):
                warnings.warn(
                    'convolution keeps unchunked radial weights: unknown radial '
                    'network'
                )
                continue
            m.__class__ = ChunkedConvolution
            m.auto = chunk == AUTO
            m.first = n == 0
            m.radial_chunk = DEFAULT_CHUNK if m.auto else int(chunk)
            n += 1
    return n
