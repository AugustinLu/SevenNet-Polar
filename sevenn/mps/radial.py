"""Radial networks of the convolutions on the Apple GPU (MPS): e3nn's
FullyConnectedNet with its normalised SiLU in one Metal kernel per derivative order.

A hidden layer of FullyConnectedNet computes h = c * silu(x @ W / k). The activation
`c * silu(z)` and its derivatives each become one elementwise kernel:

- forward, one kernel: h = c z s(z), where s is the sigmoid;
- first derivative (the force pass), one kernel: z' = c g silu'(z);
- second derivative (the backward of a force-loss training step), one kernel with two
  outputs: c gg silu'(z) for g, and c gg g silu''(z) for z.

For a force-loss training step PyTorch runs 28 elementwise operations per hidden
layer (SevenNet-PM-S, profiled): the scale factors, silu_backward, and its double
backward written out as sigmoid, subtractions and products, each a pass over the
(edges, 64) tensor; here 3 kernels and the sum of two gradients. Its saved tensors
shrink too: the kernels keep only their inputs, so less memory is held for the
backward pass. Under create_graph the second derivative falls back to PyTorch
operations, so derivatives still exist to any order. Results agree with e3nn to
float32 rounding.

The matrix products x @ W of large inputs (MPP_MIN_ROWS rows or more) run a Metal 4
matrix kernel (Metal Performance Primitives, `mpp::tensor_ops::matmul2d`), compiled
at run time like the other kernels. On these shapes it is 1.8-2.8x faster than
PyTorch's MPS matmul from 768 to 10,000 atoms on an M5 Pro: PyTorch's matmul slows
down above 32,768 rows, the kernel does not. On the forward shapes the float32 result
is PyTorch's bit for bit; products with 8 output columns or fewer (the last product
of the force backward, (rows x 64)(64 x 8)) and the last 1-8 rows of a 32,768-row
block differ by float32 rounding (up to about 4e-7 of the largest value). The
gradient to x runs the same kernel; the weight gradient (a long reduction over edges)
stays PyTorch's and runs only when the backward pass uses it (not in a force call,
nor in the force pass of a training step). Where the shader does not compile (macOS
before Metal 4), or a timing at first use finds it no faster than PyTorch on this
GPU, PyTorch's matmul is used.

This is independent of the convolution kernels in kernels.py.
"""

import os

import torch
from e3nn.nn import FullyConnectedNet

_SHADER = """#include <metal_stdlib>
using namespace metal;
// silu = z s, silu' = s (1 + z (1 - s)), silu'' = s (1 - s) (2 + z (1 - 2 s))
inline float sig(float z) { return 1.0f / (1.0f + exp(-z)); }
kernel void silu_fwd(device float* h, device const float* z, constant float& c,
    uint i [[thread_position_in_grid]]) {
  const float v = z[i];
  h[i] = c * v * sig(v);
}
kernel void silu_d1(device float* zbar, device const float* g, device const float* z,
    constant float& c, uint i [[thread_position_in_grid]]) {
  const float v = z[i], s = sig(v);
  zbar[i] = c * g[i] * s * (1.0f + v * (1.0f - s));
}
kernel void silu_d2(device float* gbar, device float* zbar, device const float* gg,
    device const float* g, device const float* z, constant float& c,
    uint i [[thread_position_in_grid]]) {
  const float v = z[i], s = sig(v), a = c * gg[i];
  gbar[i] = a * s * (1.0f + v * (1.0f - s));
  zbar[i] = a * g[i] * s * (1.0f - s) * (2.0f + v * (1.0f - 2.0f * s));
}
"""

_lib_cache = []


def _lib():
    if not _lib_cache:
        _lib_cache.append(torch.mps.compile_shader(_SHADER))
    return _lib_cache[0]


_MM_SHADER = """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// C[M, N] = A[M, K] @ B[K, N], row-major float32; one 64 x 64 tile of C per
// threadgroup
// of 4 simdgroups. Tensor extents are (innermost, outer).
kernel void mm_f32(device float* C, device float* A, device float* B,
    constant int& M, constant int& N, constant int& K,
    uint2 tg [[threadgroup_position_in_grid]]) {
  tensor<device float, dextents<int32_t, 2>, tensor_inline>
      tA(A, dextents<int32_t, 2>(K, M));
  tensor<device float, dextents<int32_t, 2>, tensor_inline>
      tB(B, dextents<int32_t, 2>(N, K));
  tensor<device float, dextents<int32_t, 2>, tensor_inline>
      tC(C, dextents<int32_t, 2>(N, M));
  constexpr auto d = matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent));
  matmul2d<d, execution_simdgroups<4>> op;
  if ((int)(tg.y + 1) * 64 <= M && (int)(tg.x + 1) * 64 <= N) {
    auto mA = tA.template slice<dynamic_extent, 64>(0, tg.y * 64);
    auto mB = tB.template slice<64, dynamic_extent>(tg.x * 64, 0);
    auto mC = tC.template slice<64, 64>(tg.x * 64, tg.y * 64);
    op.run(mA, mB, mC);
  } else {
    auto mA = tA.slice(0, tg.y * 64);
    auto mB = tB.slice(tg.x * 64, 0);
    auto mC = tC.slice(tg.x * 64, tg.y * 64);
    op.run(mA, mB, mC);
  }
}
"""

# PyTorch's MPS matmul is about 2.5x slower per row above 32,768 rows (2^15) on these
# shapes (M5 Pro, torch 2.15: (32,768 x 64)(64 x 960) 0.83 ms, 32,769 rows 2.08 ms);
# the kernel has no such step. Up to 32,768 rows the large products are within 0-15%
# and whole models gain 0-7%, within the run-to-run spread (SevenNet-PM-M at 324
# atoms 0.97-1.00x), so it starts above, where the gain does not depend on the model.
MPP_MIN_ROWS = 32769
# SEVENN_MPS_MATMUL: 'auto' (default) uses the Metal 4 kernel where it compiles and a
# timing at first use finds it at least 10% faster than PyTorch's matmul on this GPU;
# 'mpp' skips the timing; 'torch' turns it off. Any other value is an error.
MPP_MODES = ('auto', 'mpp', 'torch')
MPP_MODE = os.environ.get('SEVENN_MPS_MATMUL', 'auto').strip().lower() or 'auto'
if MPP_MODE not in MPP_MODES:
    raise ValueError(
        f'SEVENN_MPS_MATMUL={os.environ["SEVENN_MPS_MATMUL"]!r}: expected one of '
        + ', '.join(MPP_MODES)
    )
MPP_MATMUL = MPP_MODE != 'torch'
_mm_cache = {}
# What was decided in this process (for benchmark records): mode, whether the shader
# compiled, the timing (ms per launch, both ways) and whether the kernel is used.
MPP_DECISION = {'mode': MPP_MODE}


def _faster_than_torch(lib) -> bool:
    """Time a radial-sized product (65,536 x 64 by 64 x 128) both ways: 10 launches
    per sample (a single launch is mostly latency and clock ramp-up), alternated over
    5 rounds after a warm-up; medians compared. About 0.1 s, once per process."""
    import statistics
    import time

    # fixed values, not torch.randn: the timing must not move the MPS random stream;
    # float32 whatever the default dtype, since the kernel reads raw float buffers
    f32 = dict(dtype=torch.float32, device='mps')
    a = torch.full((65536, 64), 0.5, **f32)
    b = torch.full((64, 128), 0.25, **f32)
    c = torch.empty(65536, 128, **f32)

    def mpp():
        lib.mm_f32(
            c, a, b, 65536, 128, 64, threads=(2 * 128, 1024), group_size=(128, 1)
        )

    def ref():
        torch.mm(a, b, out=c)

    def sample(f):
        torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            f()
        torch.mps.synchronize()
        return time.perf_counter() - t0

    sample(mpp)
    # every entry is 64 x 0.5 x 0.25 = 8 exactly: a kernel that compiles but computes
    # wrong values on this GPU is not used
    MPP_DECISION['timing_check'] = ok = bool((c == 8.0).all())
    if not ok:
        return False
    sample(ref)
    ts = {mpp: [], ref: []}
    for _ in range(5):
        for f in (mpp, ref):
            ts[f].append(sample(f))
    t_mpp, t_ref = statistics.median(ts[mpp]) / 10, statistics.median(ts[ref]) / 10
    MPP_DECISION.update(timing_ms_mpp=1e3 * t_mpp, timing_ms_torch=1e3 * t_ref)
    return t_mpp < 0.9 * t_ref


def _mm_lib():
    """The Metal 4 matrix kernel, or None where it does not compile or is not
    faster."""
    if 'lib' not in _mm_cache:
        try:
            lib = torch.mps.compile_shader(_MM_SHADER)
        except Exception:  # no Metal 4 (older macOS): PyTorch's matmul
            lib = None
        MPP_DECISION['compiled'] = lib is not None
        if lib is not None and MPP_MODE == 'auto':
            try:
                faster = _faster_than_torch(lib)
            except Exception as e:  # the timing itself failed: keep PyTorch's matmul
                import warnings

                warnings.warn(
                    f'Metal 4 matmul timing failed ({e}); using PyTorch matmul'
                )
                faster = False
            if not faster:
                lib = None
        MPP_DECISION['used'] = lib is not None
        _mm_cache['lib'] = lib
    return _mm_cache['lib']


def _mm_kernel(a, b):
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty(m, n, device=a.device, dtype=a.dtype)
    _mm_lib().mm_f32(
        c,
        a,
        b,
        m,
        n,
        k,
        threads=((n + 63) // 64 * 128, (m + 63) // 64),
        group_size=(128, 1),
    )
    return c


def _grad_node(t):
    """The autograd node that receives the gradient of t (None if t needs none or the
    node cannot be found). Looked up outside the Function's forward, where the input
    still carries its graph."""
    if not t.requires_grad:
        return None
    try:
        return torch.autograd.graph.get_gradient_edge(t).node
    except Exception:
        return None


def _will_run(node) -> bool:
    """Whether the backward pass now running will use the gradient sent to `node`.
    A custom Function's needs_input_grad is fixed at forward time: in a force call,
    torch.autograd.grad(energy, positions), it still says the weights need a
    gradient, and PyTorch's own matmul skips that gradient where this one would
    compute it. True where the engine cannot tell (no node, or the query is missing
    in this PyTorch)."""
    if node is None:
        return True
    try:
        return bool(torch._C._will_engine_execute_node(node))
    except Exception:
        return True


def _weight_grad(a, g):
    return a.t() @ g


class _MatMul(torch.autograd.Function):
    """a @ b with the Metal 4 kernel. Gradients: to a by the same kernel, to b (a
    reduction over the rows of a) by PyTorch, and only when the running backward pass
    uses it (_will_run); both differentiable again by autograd, so derivatives exist
    to any order. The inputs are saved as given (a contiguous copy made here would
    not be connected to the caller's graph, and higher derivatives through it would
    be lost);
    only the launch reads contiguous copies."""

    @staticmethod
    def forward(ctx, a, b, b_node=None):
        ctx.save_for_backward(a, b)
        ctx.b_node = b_node
        return _mm_kernel(a.contiguous(), b.contiguous())

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        ga = gb = None
        if ctx.needs_input_grad[0]:
            ga = matmul(g, b.t())
        if ctx.needs_input_grad[1] and _will_run(ctx.b_node):
            gb = _weight_grad(a, g)
        return ga, gb, None


def _mm_ok(a, b) -> bool:
    """The kernel reads raw float32 buffers with 32-bit extents: anything else (other
    shapes, types or devices, autocast, more than 2**31 - 1 elements in an operand or
    the result) goes to PyTorch's matmul."""
    if a.dim() != 2 or b.dim() != 2 or a.shape[1] != b.shape[0] or not a.shape[1]:
        return False
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        return False
    if (
        a.device.type != 'mps'
        or b.device != a.device
        or torch.is_autocast_enabled('mps')
    ):
        return False
    return _fits_int32(a.shape[0], a.shape[1], b.shape[1])


def _fits_int32(m: int, k: int, n: int) -> bool:
    return max(m * k, k * n, m * n) < 2**31


def matmul(a, b):
    """a @ b: the Metal 4 kernel for 2-D float32 MPS tensors of MPP_MIN_ROWS rows or
    more where it compiles (and in 'auto' mode was found faster), else PyTorch."""
    if (
        MPP_MATMUL
        and a.shape[0] >= MPP_MIN_ROWS
        and _mm_ok(a, b)
        and _mm_lib() is not None
    ):
        return _MatMul.apply(a, b, _grad_node(b))
    return a @ b


class _SiluD1(torch.autograd.Function):
    """z' = c g silu'(z), the first derivative of h = c silu(z)."""

    @staticmethod
    def forward(ctx, g, z, c: float):
        ctx.save_for_backward(g, z)  # as given, see _MatMul
        ctx.c = c
        g, z = g.contiguous(), z.contiguous()
        out = torch.empty_like(z)
        if z.numel():
            _lib().silu_d1(out, g, z, c, threads=z.numel())
        return out

    @staticmethod
    def backward(ctx, gg):
        g, z = ctx.saved_tensors
        c = ctx.c
        if torch.is_grad_enabled():
            # third order and above: PyTorch operations, differentiable by autograd
            s = torch.sigmoid(z)
            d1 = s * (1 + z * (1 - s))
            d2 = s * (1 - s) * (2 + z * (1 - 2 * s))
            return c * gg * d1, c * gg * g * d2, None
        gg, g, z = gg.contiguous(), g.contiguous(), z.contiguous()
        gbar, zbar = torch.empty_like(z), torch.empty_like(z)
        if z.numel():
            _lib().silu_d2(gbar, zbar, gg, g, z, c, threads=z.numel())
        return gbar, zbar, None


class _Silu(torch.autograd.Function):
    """h = c silu(z), with c the normalisation of e3nn's normalize2mom and the
    layer's output variance."""

    @staticmethod
    def forward(ctx, z, c: float):
        ctx.save_for_backward(z)  # as given, see _MatMul
        ctx.c = c
        z = z.contiguous()
        out = torch.empty_like(z)
        if z.numel():
            _lib().silu_fwd(out, z, c, threads=z.numel())
        return out

    @staticmethod
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        return _SiluD1.apply(g, z, ctx.c), None


def radial_consts(net: FullyConnectedNet):
    """Per layer: (divisor of the weight, activation scale c or None for no
    activation), read off the e3nn module. Raises NotImplementedError for an
    activation other than a normalised SiLU."""
    out = []
    for layer in net.children():
        act = layer.act
        if act is None:
            out.append(((layer.h_in * layer.var_in / layer.var_out) ** 0.5, None))
            continue
        if getattr(act, 'f', None) is not torch.nn.functional.silu:
            raise NotImplementedError(f'radial activation {act}')
        cst = 1.0 if act._is_id else act.cst
        out.append(((layer.h_in * layer.var_in) ** 0.5, cst * layer.var_out**0.5))
    return out


class FusedRadial(FullyConnectedNet):
    """e3nn FullyConnectedNet; on the Apple GPU in float32 the activations run the
    kernels above. State dict and parameters are those of the e3nn module."""

    def _build(self):
        self._consts = radial_consts(self)

    def forward(self, x):
        if (
            x.device.type != 'mps'
            or x.dim() != 2
            or x.dtype != torch.float32
            or torch.is_autocast_enabled('mps')
        ):
            return FullyConnectedNet.forward(self, x)
        if '_consts' not in self.__dict__:
            self._build()
        for layer, (k, c) in zip(self.children(), self._consts):
            x = matmul(x, layer.weight / k)
            if c is not None:
                x = _Silu.apply(x, c)
        return x
