"""Upstream SevenNet's radial tables (sevenn/nn/radial_table.py, kept unchanged)
with second derivatives in r, on every device. Upstream's _Hermite saves t as a
constant in its backward, so under create_graph d2w/dr2 is silently missing
(training on forces, and the Born charges and field outputs of SevenNet-Polar
models that differentiate twice). The calculator converts every kernel=False
table of its model with second_order_tables()."""

import torch

from sevenn.nn.radial_table import RadialTable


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


class RadialTableD2(RadialTable):
    """Upstream's RadialTable (kernel=False), same buffers and attributes, with
    second derivatives in r (_HermiteD2): train mode, the e3nn code, the CPU. The
    fused Metal kernels read its coefficients as before. The calculator converts
    every kernel=False table of its model; upstream's CUDA tables (kernel=True)
    keep their first-order backward."""

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        if r.shape[0] == 0:
            return r.new_zeros(0, self.coef.shape[2])
        return _HermiteD2.apply(r.contiguous(), self.coef, self.r0, self.inv_h)


def second_order_tables(model) -> int:
    """RadialTable modules of model (made by upstream's tabulate_radial,
    kernel=False) to RadialTableD2: the same module with correct second
    derivatives on the PyTorch path. Returns how many."""
    n = 0
    for m in model.modules():
        if type(m) is RadialTable and not m.kernel:
            m.__class__ = RadialTableD2
            n += 1
    return n
