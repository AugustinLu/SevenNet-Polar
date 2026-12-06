"""Upstream SevenNet's radial tables (sevenn/nn/radial_table.py, kept unchanged)
with second derivatives in r, on every device. Upstream's _Hermite saves t as a
constant in its backward, so under create_graph d2w/dr2 is silently missing
(training on forces, and the Born charges and field outputs of SevenNet-Polar
models that differentiate twice). The calculator converts every table of its
model with second_order_tables(); a kernel=True table keeps upstream's CuPy
kernels on CUDA, whose backward then refuses create_graph instead of leaving the
term out.

tabulate_radial_atomic() is upstream's tabulate_radial, all or nothing: after a
fit that fails, every convolution has its radial network, input key and
denominator flag back."""

import torch

from sevenn.nn import radial_table
from sevenn.nn.radial_table import RadialTable, _HermiteKernel


class _HermiteD2(torch.autograd.Function):
    """Upstream's _Hermite (sevenn/nn/radial_table.py) with a backward that autograd
    can differentiate in r as well: upstream saves t as a constant, so under
    create_graph d2w/dr2 is silently missing. Same forward."""

    @staticmethod
    def forward(ctx, r, coef, r0: float, inv_h: float):
        u = (r - r0) * inv_h
        # as upstream, except that NaN or infinite r stays inside the table
        # (index_select on the GPU need not raise)
        n = coef.shape[0] - 1
        i = u.floor().nan_to_num(0.0).clamp_(0, n).to(torch.int64).clamp_(0, n)
        t = u - i
        rows = coef.index_select(0, i)  # (E, 4, W)
        t2 = t * t
        basis = torch.stack([torch.ones_like(t), t, t2, t2 * t], 1)  # (E, 4)
        ctx.save_for_backward(r, i, coef)
        ctx.r0, ctx.inv_h = r0, inv_h
        return torch.bmm(basis.unsqueeze(1), rows).squeeze(1)

    @staticmethod
    def backward(ctx, grad_w):
        r, i, coef = ctx.saved_tensors
        t = (r - ctx.r0) * ctx.inv_h - i  # recorded under create_graph: dt/dr = 1/h
        rows = coef.index_select(0, i)
        dbasis = torch.stack(
            [torch.zeros_like(t), torch.ones_like(t), 2 * t, 3 * t * t], 1
        )
        dw = torch.bmm(dbasis.unsqueeze(1), rows).squeeze(1)  # dw/dt
        return (dw * grad_w).sum(1) * ctx.inv_h, None, None, None


class _HermiteKernelD1(_HermiteKernel):
    """Upstream's _HermiteKernel (CuPy, CUDA): first derivatives only, so its
    backward raises under create_graph rather than drop d2w/dr2."""

    @staticmethod
    def backward(ctx, grad_w):
        if torch.is_grad_enabled():
            raise RuntimeError(
                'radial table with kernel=True: the CUDA kernels have first '
                'derivatives only (create_graph); tabulate with kernel=False'
            )
        return _HermiteKernel.backward(ctx, grad_w)


class RadialTableD2(RadialTable):
    """Upstream's RadialTable, same buffers and attributes, with second
    derivatives in r (_HermiteD2): train mode, the e3nn code, the CPU, and a
    kernel=True table off CUDA (upstream falls back to its first-order _Hermite
    there). The fused Metal kernels read its coefficients as before. A kernel=True
    table on CUDA runs upstream's kernels, which refuse create_graph."""

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        if r.shape[0] == 0:
            return r.new_zeros(0, self.coef.shape[2])
        fn = _HermiteKernelD1 if self.kernel and r.is_cuda else _HermiteD2
        return fn.apply(r.contiguous(), self.coef, self.r0, self.inv_h)


def second_order_tables(model) -> int:
    """RadialTable modules of model (made by upstream's tabulate_radial) to
    RadialTableD2: the same module with correct second derivatives on the PyTorch
    path, or an error under create_graph in upstream's CUDA kernels (kernel=True).
    Returns how many."""
    n = 0
    for m in model.modules():
        if type(m) is RadialTable:
            m.__class__ = RadialTableD2
            n += 1
    return n


_MISSING = object()


def tabulate_radial_atomic(model, num_knots, r_min, kernel=False, *, exclude=()):
    """Upstream's tabulate_radial (looked up at call time), all or nothing: it
    replaces the convolutions one by one and sets denominator_folded before each
    fit, so an error part way would leave some convolutions tabulated and one with
    its denominator marked folded but still applied by nobody. Here an error puts
    back, for every convolution, the radial network, the weight input key and the
    denominator flag, then raises. Returns the names tabulated."""
    names = ('weight_nn', 'key_weight_input', 'denominator_folded')
    saved = [
        (conv, [getattr(conv, n, _MISSING) for n in names])
        for _, conv in radial_table._convolutions(model)
    ]
    try:
        return radial_table.tabulate_radial(
            model, num_knots, r_min, kernel, exclude=exclude
        )
    except BaseException:
        for conv, values in saved:
            for name, value in zip(names, values):
                if value is not _MISSING:
                    setattr(conv, name, value)
                elif hasattr(conv, name):
                    delattr(conv, name)
        raise
