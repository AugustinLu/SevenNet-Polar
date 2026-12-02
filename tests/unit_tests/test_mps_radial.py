"""Radial networks on the Apple GPU (sevenn/mps/radial.py) against e3nn's
FullyConnectedNet. Skipped where no Apple GPU exists: a skip is not a pass."""

import copy

import pytest
import torch
from e3nn.nn import FullyConnectedNet

from sevenn.mps import radial as mps_radial
from sevenn.mps.modules import mps_torch_supported

needs_mps = pytest.mark.skipif(
    not (
        torch.backends.mps.is_available()
        and mps_torch_supported()
        and hasattr(torch.mps, 'compile_shader')
    ),
    reason='needs an Apple GPU and torch.mps.compile_shader',
)


def _pair(hs=(8, 64, 64, 96), act=torch.nn.functional.silu, seed=0):
    torch.manual_seed(seed)
    ref = FullyConnectedNet(list(hs), act).to('mps')
    fused = copy.deepcopy(ref)
    fused.__class__ = mps_radial.FusedRadial
    fused._build()
    return ref, fused


def _spy(monkeypatch):
    """Names of the kernels that run."""
    calls = []
    lib = mps_radial._lib()

    class Spy:
        def __getattr__(self, name):
            calls.append(name)
            return getattr(lib, name)

    monkeypatch.setattr(mps_radial, '_lib', lambda: Spy())
    return calls


def _close(a, b, rel=2e-5):
    scale = max(float(a.abs().max()), 1e-6)
    assert float((a - b).abs().max()) < rel * scale


def _forced_mm_lib(monkeypatch):
    """The Metal 4 kernel without the timing at first use (whose verdict depends on
    the load of the machine), so that its tests do not skip themselves on a busy day;
    skips only where the shader does not compile (no Metal 4)."""
    monkeypatch.setattr(mps_radial, 'MPP_MODE', 'mpp')
    monkeypatch.setattr(mps_radial, 'MPP_MATMUL', True)
    monkeypatch.setattr(mps_radial, '_mm_cache', {})
    lib = mps_radial._mm_lib()
    if lib is None:
        pytest.skip('no Metal 4 (the matrix shader does not compile)')
    return lib


def _spy_mm(monkeypatch):
    """Number of Metal 4 matrix-kernel launches."""
    n = [0]
    lib = _forced_mm_lib(monkeypatch)

    class Spy:
        def mm_f32(self, *a, **k):
            n[0] += 1
            return lib.mm_f32(*a, **k)

    monkeypatch.setattr(mps_radial, '_mm_lib', lambda: Spy())
    return n


@needs_mps
@pytest.mark.parametrize(
    'mkn',
    [
        (1, 8, 64),
        (37, 8, 64),
        (130, 64, 96),
        (4100, 64, 960),
        (777, 960, 64),
        (64, 64, 64),
        (65, 7, 3),
    ],
)
def test_metal4_matmul_equals_torch(mkn, monkeypatch):
    """The Metal 4 kernel, tiles cut by both edges included, against PyTorch's
    matmul."""
    _forced_mm_lib(monkeypatch)
    m, k, n = mkn
    torch.manual_seed(1)
    a, b = torch.randn(m, k, device='mps'), torch.randn(k, n, device='mps')
    _close(a @ b, mps_radial._mm_kernel(a, b), rel=1e-6)
    # zero rows (pad edges) give exactly zero
    a[: m // 2] = 0
    assert torch.equal(
        mps_radial._mm_kernel(a, b)[: m // 2], torch.zeros(m // 2, n, device='mps')
    )


@needs_mps
@pytest.mark.parametrize('kn', [(8, 64), (64, 64), (64, 960), (960, 64), (64, 96)])
def test_metal4_matmul_bit_identical_on_radial_shapes(kn, monkeypatch):
    """On the shapes of the radial networks (60,446 edges: SevenNet-PM-S at 768
    atoms) the kernel gives PyTorch's float32 result bit for bit, also through a
    view with a storage offset. This is a property of these shapes, not of every
    product."""
    _forced_mm_lib(monkeypatch)
    k, n = kn
    torch.manual_seed(6)
    a = torch.randn(60446 + 3, k, device='mps')[3:]
    b = torch.randn(k, n, device='mps') / k**0.5
    assert torch.equal(a @ b, mps_radial._mm_kernel(a.contiguous(), b))


@needs_mps
@pytest.mark.parametrize(
    'mkn', [(60446, 64, 8), (60446, 960, 8), (32769, 64, 960), (65537, 8, 64)]
)
def test_metal4_matmul_not_bit_identical_cases_are_rounding(mkn, monkeypatch):
    """Where the kernel is not PyTorch's result bit for bit: 8 output columns or
    fewer (the last product of the force backward) and a last 32,768-row block of 1-8
    rows (PyTorch's blocking). Both differ by float32 rounding only: within 2e-6 of
    the largest value of a float64 product (measured up to 1.1e-6, (rows x 960)(960 x
    8))."""
    _forced_mm_lib(monkeypatch)
    m, k, n = mkn
    torch.manual_seed(8)
    a = torch.randn(m, k, device='mps')
    b = torch.randn(k, n, device='mps') / k**0.5
    ref = a.cpu().double() @ b.cpu().double()
    got = mps_radial._mm_kernel(a, b).cpu().double()
    _close(ref, got, rel=2e-6)
    _close(ref, (a @ b).cpu().double(), rel=2e-6)


@needs_mps
def test_matmul_dispatch_contract(monkeypatch):
    """Operands the raw kernel cannot read go to PyTorch: CPU, float16, 1-D or 3-D,
    mismatched inner sizes (PyTorch's error), and products past 32-bit extents."""
    n = _spy_mm(monkeypatch)
    monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    a, b = torch.randn(70, 8), torch.randn(8, 5)
    for x, y in (
        (a, b),
        (a.to('mps').half(), b.to('mps').half()),
        (a.to('mps')[None], b.to('mps')),
    ):
        _close(
            torch.matmul(x, y).float().cpu(),
            mps_radial.matmul(x, y).float().cpu(),
            rel=1e-3,
        )
    with pytest.raises(RuntimeError):
        mps_radial.matmul(a.to('mps'), torch.randn(7, 5, device='mps'))
    assert n[0] == 0
    assert mps_radial._fits_int32(2**20, 64, 2**10)
    assert not mps_radial._fits_int32(2**22, 64, 2**10)  # result of 2**32 entries
    mps_radial.matmul(a.to('mps'), b.to('mps'))
    assert n[0] == 1


@needs_mps
def test_matmul_timing_leaves_the_mps_random_stream_alone(monkeypatch):
    """The timing at first use draws no random numbers on the GPU."""
    lib = _forced_mm_lib(monkeypatch)
    torch.manual_seed(7)
    want = torch.randn(5, device='mps')
    torch.manual_seed(7)
    mps_radial._faster_than_torch(lib)
    assert torch.equal(want, torch.randn(5, device='mps'))
    assert {'timing_ms_mpp', 'timing_ms_torch'} <= set(mps_radial.MPP_DECISION)


@needs_mps
def test_first_use_timing_is_float32_under_another_default_dtype(monkeypatch):
    """The timing tensors are float32 whatever torch's default dtype (a float16
    default used to give the float32 kernel half-size buffers), and the timing checks
    the kernel's result before trusting its speed."""
    lib = _forced_mm_lib(monkeypatch)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        mps_radial._faster_than_torch(lib)
    finally:
        torch.set_default_dtype(old)
    assert mps_radial.MPP_DECISION['timing_check'] is True


def test_unknown_matmul_mode_is_an_error():
    """SEVENN_MPS_MATMUL accepts auto, mpp and torch; 'off', 'half' or a typo used to
    select the kernel silently without its timing."""
    import os
    import subprocess
    import sys

    env = dict(os.environ, SEVENN_MPS_MATMUL='off')
    r = subprocess.run(
        [sys.executable, '-c', 'import sevenn.mps.radial'],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode != 0 and 'SEVENN_MPS_MATMUL' in r.stderr
    env['SEVENN_MPS_MATMUL'] = ' Torch '
    r = subprocess.run(
        [sys.executable, '-c', 'import sevenn.mps.radial as m; print(m.MPP_MODE)'],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0 and r.stdout.strip() == 'torch'


@needs_mps
def test_matmul_falls_back_to_torch(monkeypatch):
    """Small inputs, SEVENN_MPS_MATMUL=torch, or no Metal 4: PyTorch's matmul."""
    n = _spy_mm(monkeypatch)
    a, b = torch.randn(100, 8, device='mps'), torch.randn(8, 64, device='mps')
    mps_radial.matmul(a, b)  # below MPP_MIN_ROWS
    monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    monkeypatch.setattr(mps_radial, 'MPP_MATMUL', False)
    mps_radial.matmul(a, b)
    assert n[0] == 0
    monkeypatch.setattr(mps_radial, 'MPP_MATMUL', True)
    mps_radial.matmul(a, b)
    assert n[0] == 1
    monkeypatch.setattr(mps_radial, '_mm_lib', lambda: None)
    _close(a @ b, mps_radial.matmul(a, b), rel=1e-6)


@needs_mps
def test_metal4_kernel_dropped_where_not_faster(monkeypatch):
    """In 'auto' mode a timing at first use decides; a GPU where the kernel is not
    faster, or where the timing fails, gets PyTorch's matmul."""
    _forced_mm_lib(monkeypatch)
    monkeypatch.setattr(mps_radial, '_mm_cache', {})
    monkeypatch.setattr(mps_radial, 'MPP_MODE', 'auto')
    monkeypatch.setattr(mps_radial, '_faster_than_torch', lambda lib: False)
    assert mps_radial._mm_lib() is None
    assert mps_radial.MPP_DECISION['used'] is False

    def boom(lib):
        raise RuntimeError('no memory')

    monkeypatch.setattr(mps_radial, '_mm_cache', {})
    monkeypatch.setattr(mps_radial, '_faster_than_torch', boom)
    with pytest.warns(UserWarning, match='timing failed'):
        assert mps_radial._mm_lib() is None
    monkeypatch.setattr(mps_radial, '_mm_cache', {})
    monkeypatch.setattr(mps_radial, 'MPP_MODE', 'mpp')  # skips the timing
    assert mps_radial._mm_lib() is not None


@needs_mps
@pytest.mark.parametrize('metal4', [False, True])
@pytest.mark.parametrize('hs', [(8, 64, 64, 96), (8, 32, 7), (5, 16, 16, 16, 3)])
def test_radial_derivatives_equal_e3nn(hs, metal4, monkeypatch):
    """Forward, the force pass with create_graph, and the backward of a force-loss
    step (parameter gradients included) without create_graph, as in training; with
    the
    matrix products on PyTorch and on the Metal 4 kernel."""
    ref, fused = _pair(hs)
    calls = _spy(monkeypatch)
    if metal4:
        n_mm = _spy_mm(monkeypatch)
        monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    E = 37
    x = torch.randn(E, hs[0], device='mps')
    q = torch.randn(E, hs[-1], device='mps')
    r = torch.randn(E, hs[0], device='mps')
    got = {}
    for name, net in (('ref', ref), ('fused', fused)):
        xi = x.clone().requires_grad_(True)
        out = net(xi)
        (g1,) = torch.autograd.grad((out * q).sum(), xi, create_graph=True)
        loss = out.pow(2).sum() + (g1 * r).sum() + g1.pow(2).sum()
        g2 = torch.autograd.grad(loss, [xi] + list(net.parameters()))
        got[name] = [out.detach(), g1.detach()] + list(g2)
    assert {'silu_fwd', 'silu_d1', 'silu_d2'} <= set(calls)
    if metal4:
        assert n_mm[0] > 0
    for a, b in zip(got['ref'], got['fused']):
        _close(a, b)


@needs_mps
@pytest.mark.parametrize('metal4', [False, True])
def test_radial_third_order_equals_e3nn(metal4, monkeypatch):
    """Under create_graph the second derivative falls back to PyTorch operations, so
    a third derivative exists and equals e3nn's (also through the Metal 4 matmul)."""
    if metal4:
        _spy_mm(monkeypatch)
        monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    ref, fused = _pair((8, 16, 16, 4))
    x = torch.randn(11, 8, device='mps')
    got = []
    for net in (ref, fused):
        xi = x.clone().requires_grad_(True)
        (g1,) = torch.autograd.grad(net(xi).sum(), xi, create_graph=True)
        (g2,) = torch.autograd.grad(g1.pow(2).sum(), xi, create_graph=True)
        (g3,) = torch.autograd.grad(g2.sum(), xi)
        got.append((g1.detach(), g2.detach(), g3))
    for a, b in zip(*got):
        _close(a, b)


@needs_mps
@pytest.mark.parametrize('metal4', [False, True])
def test_radial_hessian_loss_parameter_gradients_equal_e3nn(metal4, monkeypatch):
    """A loss on a Hessian-vector product (as in Hessian-supervised training): its
    parameter gradients need the graph of the first and second derivatives through
    the
    matrix products and the activations."""
    if metal4:
        _spy_mm(monkeypatch)
        monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    ref, fused = _pair((3, 5, 5, 2))
    x = torch.randn(13, 3, device='mps')
    v = torch.randn(13, 3, device='mps')
    got = []
    for net in (ref, fused):
        xi = x.clone().requires_grad_(True)
        (g1,) = torch.autograd.grad(net(xi).pow(2).sum(), xi, create_graph=True)
        (hv,) = torch.autograd.grad((g1 * v).sum(), xi, create_graph=True)
        loss = hv.pow(2).sum() + g1.pow(2).sum()
        got.append(
            [hv.detach()] + list(torch.autograd.grad(loss, list(net.parameters())))
        )
    for a, b in zip(*got):
        _close(a, b)


@needs_mps
def test_metal4_matmul_mixed_derivatives_with_noncontiguous_inputs(monkeypatch):
    """Mixed higher derivatives of the matmul wrapper with transposed
    (non-contiguous) operands equal PyTorch's, to fourth order."""
    _spy_mm(monkeypatch)
    monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    torch.manual_seed(3)
    A0 = torch.randn(6, 70, device='mps', requires_grad=True)  # a = A0.t(): 70 x 6
    B0 = torch.randn(9, 6, device='mps', requires_grad=True)  # b = B0.t(): 6 x 9
    got = []
    for mm in (torch.matmul, mps_radial.matmul):
        a, b = A0.t(), B0.t()
        out = mm(a * a, b)
        (ga,) = torch.autograd.grad(out.pow(2).sum(), A0, create_graph=True)
        (gb,) = torch.autograd.grad(ga.pow(2).sum(), B0, create_graph=True)
        (gaa,) = torch.autograd.grad(gb.pow(2).sum(), A0, create_graph=True)
        (gbb,) = torch.autograd.grad(gaa.pow(2).sum(), B0)
        got.append((out.detach(), ga.detach(), gb.detach(), gaa.detach(), gbb))
    for a, b in zip(*got):
        _close(a, b, rel=1e-4)


@needs_mps
def test_silu_second_derivative_of_a_noncontiguous_input():
    """The activation kernels on a transposed input: values and derivatives to third
    order equal PyTorch's."""
    torch.manual_seed(4)
    c = 1.7
    Z0 = torch.randn(16, 40, device='mps', requires_grad=True)
    got = []
    for f in (
        lambda z: c * torch.nn.functional.silu(z),
        lambda z: mps_radial._Silu.apply(z, c),
    ):
        h = f(Z0.t())
        (g1,) = torch.autograd.grad(h.pow(2).sum(), Z0, create_graph=True)
        (g2,) = torch.autograd.grad(g1.pow(2).sum(), Z0, create_graph=True)
        (g3,) = torch.autograd.grad(g2.sum(), Z0)
        got.append((h.detach(), g1.detach(), g2.detach(), g3))
    for a, b in zip(*got):
        _close(a, b, rel=1e-4)


@needs_mps
def test_metal4_matmul_skips_weight_gradients_nobody_uses(monkeypatch):
    """A force call (gradient to the input only) computes no weight gradient, as
    PyTorch's own matmul does not; a training step still gets every weight gradient,
    equal to e3nn's."""
    _spy_mm(monkeypatch)
    monkeypatch.setattr(mps_radial, 'MPP_MIN_ROWS', 1)
    n = [0]
    wg = mps_radial._weight_grad
    monkeypatch.setattr(
        mps_radial,
        '_weight_grad',
        lambda a, g: n.__setitem__(0, n[0] + 1) or wg(a, g),
    )
    ref, fused = _pair((8, 64, 64, 96))
    x = torch.randn(300, 8, device='mps', requires_grad=True)
    torch.autograd.grad(fused(x).sum(), x)  # force call
    assert n[0] == 0
    # force-loss training step: weight gradients only in the final backward
    got = []
    for net in (ref, fused):
        xi = x.detach().clone().requires_grad_(True)
        out = net(xi)
        (g1,) = torch.autograd.grad(out.sum(), xi, create_graph=True)
        n[0] = 0
        loss = out.pow(2).sum() + g1.pow(2).sum()
        got.append(torch.autograd.grad(loss, list(net.parameters())))
    assert n[0] > 0
    for a, b in zip(*got):
        _close(a, b)


@needs_mps
def test_radial_zero_input_gives_zero_and_empty_works():
    """Pad edges (zero embedding) must give exactly zero weights; no edges at all
    gives an empty result."""
    _, fused = _pair()
    assert torch.equal(
        fused(torch.zeros(5, 8, device='mps')), torch.zeros(5, 96, device='mps')
    )
    x = torch.zeros(0, 8, device='mps', requires_grad=True)
    out = fused(x)
    assert out.shape == (0, 96)
    (g,) = torch.autograd.grad(out.sum(), x, create_graph=True)
    assert g.shape == (0, 8)


def test_radial_consts_reject_other_activations():
    with pytest.raises(NotImplementedError):
        mps_radial.radial_consts(FullyConnectedNet([4, 8, 2], torch.tanh))
    consts = mps_radial.radial_consts(
        FullyConnectedNet([4, 8, 2], torch.nn.functional.silu)
    )
    assert consts[0][1] is not None and consts[1][1] is None


@needs_mps
def test_enable_switches_radial_networks_and_disable_restores():
    from test_mps import _graph, _model, _run

    from sevenn.mps.modules import disable, enable

    model = _model()
    ref = _run(model, _graph())
    keys = list(model.state_dict())
    report = enable(model)
    nets = [m for m in model.modules() if isinstance(m, FullyConnectedNet)]
    assert report['radial_fused'] == 3 and report['radial_e3nn'] == 0
    assert all(type(m) is mps_radial.FusedRadial for m in nets)
    assert list(model.state_dict()) == keys
    got = _run(model, _graph())
    for k in ref:
        _close(ref[k], got[k])
    disable(model)
    assert all(type(m) is FullyConnectedNet for m in nets)
    assert enable(model, parts='conv')['radial_fused'] == 0
