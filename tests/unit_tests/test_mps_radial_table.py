"""Radial tables read inside the fused Metal kernels (sevenn/mps/table.py; tables
from upstream's sevenn/nn/radial_table.py)."""

import pathlib
from types import SimpleNamespace

import pytest
import torch
from test_mps import (
    _build,
    _close,
    _config,
    _e3nn_on_gpu,
    _fused_convolution,
    _graph,
    _run,
    needs_mps,
)

import sevenn._keys as KEY
from sevenn import mps


def _tabulated_model(knots=64):
    from sevenn.nn.radial_table import tabulate_radial

    model = _build(_config())  # on the CPU: upstream fits in float64 from a CPU copy
    model.set_is_batch_data(False)
    names = tabulate_radial(model, knots)
    assert names
    return _e3nn_on_gpu(model).eval()  # the tests switch the kernels on themselves


@needs_mps
def test_table_kernels_equal_the_fused_kernels_with_the_table_weights():
    """TableUvu (weights interpolated in the kernels) against FusedUvu with the
    weights of upstream's RadialTable, values and first derivatives to x, y and r;
    create_graph raises."""
    from sevenn.mps.kernels import EdgePlan, FusedUvu, TableUvu, table_coords
    from sevenn.nn.radial_table import RadialTable

    _, K, _, _, _, _ = _fused_convolution()
    torch.manual_seed(5)
    N, E, knots, r0, r1 = 6, 37, 33, 0.0, 4.0
    h = (r1 - r0) / (knots - 1)
    table = RadialTable(torch.randn(knots - 1, 4, K.nw, device='mps'), r0, h)
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps', requires_grad=True)
    r = (torch.rand(E, device='mps') * 3.8 + 0.1).requires_grad_()
    gout = torch.randn(N, K.nout, device='mps')
    plan = EdgePlan().get(idx, N)
    ref = FusedUvu.apply(x, y, table(r), K, plan)
    g_ref = torch.autograd.grad(ref, (x, y, r), gout)
    tab = table.coef.transpose(1, 2).contiguous()
    kk, tt = table_coords(r, r0, 1.0 / h, knots - 1)
    out = TableUvu.apply(x, y, r, tab, kk, tt, 1.0 / h, K, plan)
    g = torch.autograd.grad(out, (x, y, r), gout)
    _close({'o': ref.detach().cpu()}, {'o': out.detach().cpu()}, rel=1e-5)
    _close(
        {i: a.cpu() for i, a in enumerate(g_ref)},
        {i: a.cpu() for i, a in enumerate(g)},
        rel=1e-5,
    )
    with pytest.raises(RuntimeError, match='first derivatives only'):
        out = TableUvu.apply(x, y, r, tab, kk, tt, 1.0 / h, K, plan)
        torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)


@needs_mps
def test_tabulated_model_in_the_kernels_equals_upstream_table_code(monkeypatch):
    """A whole Polar model (energy, forces, stress, Z*, dielectric tensor) with
    radial tables: the fused kernels reading the tables against the fused
    convolutions fed by upstream's RadialTable module (train-mode path) and
    against e3nn's convolutions with the same tables."""
    from sevenn.mps import kernels as mps_fused
    from sevenn.mps import modules as mps_opt

    graph = _graph()
    ref_e3nn = _run(_tabulated_model(), graph)
    model = _tabulated_model()
    report = mps_opt.enable(model)
    assert report['conv_radial_table'] == report['conv_fused'] > 0
    calls = []
    apply = mps_fused.TableUvu.apply
    monkeypatch.setattr(
        mps_fused.TableUvu, 'apply', lambda *a: calls.append(1) or apply(*a)
    )
    out = _run(model, graph)
    assert len(calls) == report['conv_fused']
    polar = (KEY.PRED_BORN_EFFECTIVE_CHARGES, KEY.PRED_DIELECTRIC_TENSOR)
    assert all(k in ref_e3nn and k in out for k in polar)
    _close(ref_e3nn, out)
    model.train()  # train mode: the table module's own PyTorch code
    calls.clear()
    out_train = _run(model, graph)
    assert not calls
    _close(ref_e3nn, out_train)


@needs_mps
def test_tabulated_model_matches_the_exact_model():
    from sevenn.mps import modules as mps_opt

    graph = _graph()
    exact = _e3nn_on_gpu(_build(_config())).eval()
    exact.set_is_batch_data(False)
    mps_opt.enable(exact)
    model = _tabulated_model(knots=512)
    mps_opt.enable(model)
    _close(_run(exact, graph), _run(model, graph), rel=1e-4)


@needs_mps
def test_calculator_radial_table_with_padding_and_chunking_switch(monkeypatch):
    """SevenNetCalculator(radial_table=True) and SEVENN_MPS_RADIAL_TABLE: padded
    edges, the caller's model left exact, chunking skipped for tabulated
    convolutions, same results as upstream's table code on e3nn."""
    from ase.build import bulk

    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable

    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)
    res = []
    for kw, env in (
        (dict(radial_table=True, radial_knots=128, mps_opt='off'), ''),
        (dict(radial_table=True, radial_knots=128), ''),
        ({}, '128'),
        ({}, '128'),
    ):
        monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', env)
        monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'on' if len(res) == 3 else '')
        model = _build(_config())
        off = (
            kw.pop('mps_opt', None) == 'off'
        )  # the reference e3nn code on the Apple GPU
        monkeypatch.setenv('SEVENN_DISABLE_MPS', '1' if off else '')
        calc = SevenNetCalculator(
            model, file_type='model_instance', device='mps', **kw
        )
        monkeypatch.setenv('SEVENN_DISABLE_MPS', '')
        assert not any(isinstance(m, RadialTable) for m in model.modules())
        assert calc.radial_knots == 128
        tables = [m for m in calc.model.modules() if isinstance(m, RadialTable)]
        assert len(tables) == 3 and {m.coef.shape[0] for m in tables} == {127}
        a = at.copy()
        a.calc = calc
        res.append(
            {
                'e': torch.tensor([a.get_potential_energy()]),
                'f': torch.tensor(a.get_forces()),
                's': torch.tensor(a.get_stress()),
            }
        )
        if not off:
            rep = mps.report(calc.model)
            assert (
                rep['conv_radial_table'] == 3
                and rep.get('conv_radial_chunked', 0) == 0
            )
            plan = calc.model._mps_plan
            assert plan.num_real < plan.num_edges  # padded
    for r in res[1:]:
        _close(res[0], r)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', '')
    calc = SevenNetCalculator(
        _build(_config()), file_type='model_instance', device='mps'
    )
    assert calc.radial_knots == 0 and 'conv_radial_table' not in mps.report(
        calc.model
    )


@pytest.mark.parametrize(
    'value, out',
    [
        ('', (None, None)),
        ('0', (False, None)),
        ('off', (False, None)),
        ('on', (True, None)),
        ('1024', (True, 1024)),
    ],
)
def test_table_switch_from_the_environment(value, out, monkeypatch):
    from sevenn.mps import table as mps_table

    monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', value)
    assert mps_table.table_from_env() == out
    for default in (False, True):
        on = default if out[0] is None else out[0]
        assert mps_table.choose(None, None, 'mps', default) == (
            on,
            out[1],
            out[0] is not None,
        )
        # the argument wins, and the variable is not read at all
        assert mps_table.choose(False, None, 'mps', default) == (False, None, True)
    assert mps_table.choose(None, None, 'cpu', False) == (
        False,
        None,
        False,
    )  # the variable is for the Apple GPU


@needs_mps
def test_tables_are_the_default_for_checkpoints_on_the_apple_gpu(monkeypatch):
    """As upstream's calculator: a checkpoint by name or path is tabulated by default
    (here on the Apple GPU with the fused kernels, a 0.01 A step: 501 knots for
    7net-0); radial_table=False, SEVENN_MPS_RADIAL_TABLE=off and
    SEVENN_DISABLE_MPS=1 keep the exact radial networks."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable

    def tables(calc):
        return {
            m.coef.shape[0]
            for m in calc.model.modules()
            if isinstance(m, RadialTable)
        }

    monkeypatch.delenv('SEVENN_MPS_RADIAL_TABLE', raising=False)
    monkeypatch.delenv('SEVENN_DISABLE_MPS', raising=False)
    monkeypatch.delenv('SEVENN_MPS_RADIAL_CHUNK', raising=False)
    calc = SevenNetCalculator('7net-0', device='mps')
    assert calc.radial_knots == 501 and tables(calc) == {500}
    assert mps.report(calc.model)['conv_radial_table'] == 5
    assert not tables(SevenNetCalculator('7net-0', device='mps', radial_table=False))
    monkeypatch.setenv('SEVENN_DISABLE_MPS', '1')
    assert not tables(SevenNetCalculator('7net-0', device='mps'))
    monkeypatch.delenv('SEVENN_DISABLE_MPS')
    monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', 'off')
    assert not tables(SevenNetCalculator('7net-0', device='mps'))


@pytest.mark.parametrize('value', ['yes', '1', '-5', '1.5'])
def test_unknown_table_setting_is_an_error(value, monkeypatch):
    from sevenn.mps import table as mps_table

    monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', value)
    with pytest.raises(ValueError, match='SEVENN_MPS_RADIAL_TABLE'):
        mps_table.table_from_env()


@pytest.mark.parametrize(
    'r_on, cutoff, r_min, out',
    [
        (4.5, 5.0, 0.0, 501),  # 7net-0
        (5.5, 6.0, 0.0, 601),  # 7net-omni
        (None, 6.0, 0.0, 601),  # SevenNet-PM-S, SevenNet-PM-M
        (3.5, 4.0, 0.0, 401),
        (4.5, 5.0, 0.5, 451),
        (None, 4.123, 0.0, 414),  # not a multiple of the step: one interval more
    ],
)
def test_default_knots_follow_a_0_01_angstrom_step(r_on, cutoff, r_min, out):
    import warnings

    from sevenn.mps import table as mps_table

    cut = SimpleNamespace(r_on=r_on) if r_on is not None else SimpleNamespace()
    model = SimpleNamespace(
        _modules={'edge_embedding': SimpleNamespace(cutoff_function=cut)},
        cutoff=cutoff,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert mps_table.step_knots(model, r_min) == out
        assert mps_table.default_knots(model, 'mps', r_min) == out
    assert (cutoff - r_min) / (out - 1) <= 0.01 + 1e-12
    if r_on is not None:  # r_on is a knot of the uniform grid
        n = (out - 1) * (r_on - r_min) / (cutoff - r_min)
        assert abs(n - round(n)) < 1e-9


@needs_mps
def test_table_backward_in_chunks_of_edges_equals_one_launch(monkeypatch):
    """The y/w kernel of the radial-table path over chunks of edges (table_yw_chunk)
    gives the gradients of one launch, through the calculator with padded edges
    (pad edges in the last chunk) and through TableUvu."""
    from ase.build import bulk

    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import kernels as mps_fused
    from sevenn.mps.kernels import EdgePlan, TableUvu, table_coords
    from sevenn.nn.radial_table import RadialTable

    _, K, _, _, _, _ = _fused_convolution()
    torch.manual_seed(7)
    N, E, knots = 6, 37, 33
    h = 4.0 / (knots - 1)
    table = RadialTable(torch.randn(knots - 1, 4, K.nw, device='mps'), 0.0, h)
    tab = table.coef.transpose(1, 2).contiguous()
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps', requires_grad=True)
    r = (torch.rand(E, device='mps') * 3.8 + 0.1).requires_grad_()
    gout = torch.randn(N, K.nout, device='mps')
    plan = EdgePlan().get(idx, N)
    kk, tt = table_coords(r, 0.0, 1.0 / h, knots - 1)

    def grads():
        out = TableUvu.apply(x, y, r, tab, kk, tt, 1.0 / h, K, plan)
        return {
            i: g.cpu()
            for i, g in enumerate(torch.autograd.grad(out, (x, y, r), gout))
        }

    one = grads()
    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)

    def calc_out():
        calc = SevenNetCalculator(
            _build(_config()),
            file_type='model_instance',
            device='mps',
            radial_table=True,
            radial_knots=128,
        )
        a = at.copy()
        a.calc = calc
        res = {'f': torch.tensor(a.get_forces()), 's': torch.tensor(a.get_stress())}
        plan = calc.model._mps_plan
        assert plan.num_real < plan.num_edges  # padded
        return res, plan.num_edges

    ref, n_edges = calc_out()
    monkeypatch.setattr(mps_fused, 'TABLE_YW_MIN_EDGES', 1)
    monkeypatch.setattr(mps_fused, 'TABLE_YW_BYTES', 1)  # one edge per launch
    calls = []
    lib_call = mps_fused._lib

    class Spy:  # counts the launches of the radial-table y/w kernel
        def __init__(self, lib, table):
            self.lib, self.table = lib, table

        def __getattr__(self, name):
            fn = getattr(self.lib, name)
            if name != 'uvu_adj_yw' or not self.table:
                return fn
            return lambda *a, **k: calls.append(1) or fn(*a, **k)

    def spy(src):
        return Spy(lib_call(src), 'rt_cubic' in src)

    monkeypatch.setattr(mps_fused, '_lib', spy)
    _close(one, grads(), rel=1e-5)
    assert len(calls) == E
    calls.clear()
    out, _ = calc_out()
    assert len(calls) >= n_edges  # every convolution in one-edge launches
    _close(ref, out, rel=1e-5)


# ---- second derivatives, the default rule, caches and input checks ----


def _hessian_diagonal(table, r, g):
    def energy(rr):
        w = table(rr)
        return (w * g).sum() + (w**2).sum()  # dE/dw depends on r too

    (f,) = torch.autograd.grad(energy(r), r, create_graph=True)
    return (
        torch.stack(
            [
                torch.autograd.grad(f[i], r, retain_graph=True)[0][i]
                for i in range(r.shape[0])
            ]
        ),
        energy,
    )


def test_table_second_derivatives_equal_finite_differences():
    """RadialTableD2 (what the calculator makes of upstream's RadialTable): d2E/dr2
    under create_graph equals finite differences, below the first knot, inside,
    just past a knot (1e-3 A, where d2w/dr2 jumps) and beyond the cutoff.
    Upstream's _Hermite keeps t constant in its backward and gives other numbers
    (reported upstream)."""
    from sevenn.mps.table import RadialTableD2
    from sevenn.nn.radial_table import RadialTable

    torch.manual_seed(0)
    knots, W, r0, r1 = 17, 5, 0.5, 4.5
    h = (r1 - r0) / (knots - 1)
    coef = torch.randn(knots - 1, 4, W, dtype=torch.float64)
    up, d2 = RadialTable(coef, r0, h), RadialTableD2(coef, r0, h)
    r = torch.tensor(
        [0.2, 0.93, r0 + 5 * h + 1e-3, 2.9, 4.6],
        dtype=torch.float64,
        requires_grad=True,
    )
    g = torch.randn(r.shape[0], W, dtype=torch.float64)
    H, energy = _hessian_diagonal(d2, r, g)
    eps = 1e-6
    fd = []
    for i in range(r.shape[0]):

        def f(dr, i=i):
            rr = r.detach().clone()
            rr[i] += dr
            rr.requires_grad_()
            return torch.autograd.grad(energy(rr), rr)[0][i]

        fd.append((f(eps) - f(-eps)) / (2 * eps))
    fd = torch.stack(fd)
    assert torch.allclose(H, fd, rtol=1e-6, atol=1e-6), (H, fd)
    H_up, _ = _hessian_diagonal(up, r, g)
    assert not torch.allclose(
        H_up, fd, rtol=1e-3
    )  # upstream's backward: d2w/dr2 missing
    # first order and values unchanged
    assert torch.equal(up(r), d2(r))
    assert torch.allclose(
        torch.autograd.grad(energy(r), r)[0],
        torch.autograd.grad((up(r) * g).sum() + (up(r) ** 2).sum(), r)[0],
    )


def test_calculator_tables_have_second_derivatives_on_every_device():
    """The calculator's tables (explicit request, here on the CPU) are RadialTableD2,
    never upstream's first-order-only module: train mode, SEVENN_DISABLE_MPS=1 and
    other devices give correct second derivatives."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps.table import RadialTableD2
    from sevenn.nn.radial_table import RadialTable

    calc = SevenNetCalculator(
        _build(_config()),
        file_type='model_instance',
        device='cpu',
        radial_table=True,
        radial_knots=64,
    )
    tables = [m for m in calc.model.modules() if isinstance(m, RadialTable)]
    assert len(tables) == 3 and all(type(m) is RadialTableD2 for m in tables)
    assert not any(m.training for m in tables)  # the calculator is in eval mode


def test_invalid_variable_is_ignored_when_the_argument_decides(monkeypatch):
    from sevenn.mps import table as mps_table

    monkeypatch.setenv('SEVENN_MPS_RADIAL_TABLE', 'yes')
    assert mps_table.choose(False, None, 'mps', True) == (False, None, True)
    assert mps_table.choose(True, 64, 'mps', False) == (True, 64, True)
    with pytest.raises(ValueError, match='SEVENN_MPS_RADIAL_TABLE'):
        mps_table.choose(None, None, 'mps', True)


def test_unalignable_r_on_warns():
    from sevenn.mps import table as mps_table

    cut = SimpleNamespace(r_on=4.123456789)
    model = SimpleNamespace(
        _modules={'edge_embedding': SimpleNamespace(cutoff_function=cut)}, cutoff=5.0
    )
    with pytest.warns(UserWarning, match='not on a knot'):
        assert mps_table.step_knots(model, 0.0) == 501


@needs_mps
def test_table_coords_keep_nan_and_inf_in_range():
    from sevenn.mps.kernels import table_coords

    r = torch.tensor(
        [float('nan'), float('inf'), -float('inf'), 1.0, 10.0], device='mps'
    )
    kk, tt = table_coords(r, 0.0, 2.0, 7)
    k = kk.cpu()
    assert k.dtype == torch.int32 and int(k.min()) >= 0 and int(k.max()) <= 6
    assert torch.isnan(tt[0].cpu()) and not torch.isfinite(tt[1].cpu())
    assert (
        int(k[3]) == 2 and float(tt[3]) == 0.0
    )  # on a knot: t = 0 of the interval it starts
    assert int(k[4]) == 6  # beyond the last knot: the last cubic, extrapolated


def _check_table_kernels(K, r, knots, r0, r1, seed=5):
    """TableUvu against FusedUvu fed by upstream's RadialTable weights, values and
    first derivatives."""
    from sevenn.mps.kernels import EdgePlan, FusedUvu, TableUvu, table_coords
    from sevenn.nn.radial_table import RadialTable

    torch.manual_seed(seed)
    N, E = 6, r.shape[0]
    h = (r1 - r0) / (knots - 1)
    table = RadialTable(torch.randn(knots - 1, 4, K.nw, device='mps'), r0, h)
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps', requires_grad=True)
    r = r.to('mps').requires_grad_()
    gout = torch.randn(N, K.nout, device='mps')
    plan = EdgePlan().get(idx, N)
    ref = FusedUvu.apply(x, y, table(r), K, plan)
    g_ref = torch.autograd.grad(ref, (x, y, r), gout)
    kk, tt = table_coords(r, r0, 1.0 / h, knots - 1)
    out = TableUvu.apply(
        x, y, r, table.coef.transpose(1, 2).contiguous(), kk, tt, 1.0 / h, K, plan
    )
    g = torch.autograd.grad(out, (x, y, r), gout)
    _close({'o': ref.detach().cpu()}, {'o': out.detach().cpu()}, rel=1e-5)
    _close(
        {i: a.cpu() for i, a in enumerate(g_ref)},
        {i: a.cpu() for i, a in enumerate(g)},
        rel=1e-5,
    )


@needs_mps
def test_table_kernels_at_the_ends_of_the_table_and_on_knots():
    """r below the first knot (the first cubic extrapolated), exactly on knots, at
    the last knot (the cutoff) and beyond it, as upstream's RadialTable."""
    _, K, _, _, _, _ = _fused_convolution()
    knots, r0, r1 = 33, 0.5, 4.5
    h = (r1 - r0) / (knots - 1)
    r = torch.tensor(
        [0.0, 0.2, r0, r0 + h, r0 + 7 * h, 2.345, r1 - 1e-4, r1, r1 + 0.3, 5.5]
    )
    _check_table_kernels(K, r, knots, r0, r1)


@needs_mps
@pytest.mark.parametrize('channel, lmax', [(32, 3), (64, 2)])
def test_table_kernels_with_simd_layouts(channel, lmax):
    """Wider models take the SIMD branch of the kernels (and several y groups): the
    table path agrees there too."""
    from sevenn.calculator import SevenNetCalculator

    calc = SevenNetCalculator(
        _build(_config(channel=channel, lmax=lmax)),
        file_type='model_instance',
        device='mps',
    )
    for name in ('0_convolution', '1_convolution'):
        K = calc.model._modules[name]._kernels
        assert K.simd
        torch.manual_seed(3)
        r = torch.rand(97) * 3.8 + 0.1
        _check_table_kernels(K, r, 65, 0.0, 4.0)
    if lmax == 3:  # several y groups
        assert any(
            calc.model._modules[n]._kernels.ngy > 1
            for n in ('0_convolution', '1_convolution')
        )


@needs_mps
def test_xplor_model_with_tables_in_the_kernels_matches_the_exact_model():
    """An XPLOR cutoff (as 7net-0, 7net-omni) with the default knots (r_on on a
    knot), through the calculator."""
    from ase.build import bulk

    from sevenn.calculator import SevenNetCalculator

    cfg = _config(
        cutoff_function={'cutoff_function_name': 'XPLOR', 'cutoff_on': 3.5}
    )
    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.15, seed=2)
    out = []
    for kw in (dict(radial_table=False), dict(radial_table=True)):
        calc = SevenNetCalculator(
            _build(cfg), file_type='model_instance', device='mps', **kw
        )
        a = at.copy()
        a.calc = calc
        out.append(
            (
                calc,
                {
                    'e': torch.tensor([a.get_potential_energy()]),
                    'f': torch.tensor(a.get_forces()),
                    's': torch.tensor(a.get_stress()),
                },
            )
        )
    (_, exact), (calc, table) = out
    assert calc.radial_knots == 401  # 0.01 A on [0, 4]: r_on = 3.5 is a knot
    assert mps.report(calc.model)['conv_radial_table'] == 3
    _close(exact, table, rel=1e-4)


@needs_mps
def test_default_tables_only_where_the_kernels_run(monkeypatch):
    """The implicit default is decided after the runtime has switched the model: a
    convolution the fused kernels do not take keeps its exact radial network; no
    compile_shader (e3nn on the GPU) means no tables."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import modules as mps_opt
    from sevenn.nn.radial_table import RadialTable

    monkeypatch.delenv('SEVENN_MPS_RADIAL_TABLE', raising=False)
    monkeypatch.delenv('SEVENN_MPS_RADIAL_CHUNK', raising=False)
    monkeypatch.delenv('SEVENN_DISABLE_MPS', raising=False)

    def tabulated(calc):
        return sorted(
            n
            for n, m in calc.model._modules.items()
            if n.endswith('_convolution') and isinstance(m.weight_nn, RadialTable)
        )

    calc = SevenNetCalculator('7net-0', device='mps')
    assert len(tabulated(calc)) == 5
    real = mps_opt.FusedTP
    seen = []

    def refuse_second(tp):
        seen.append(1)
        if len(seen) % 5 == 2:  # the second convolution of each enable()
            raise NotImplementedError('test: not taken')
        return real(tp)

    monkeypatch.setattr(mps_opt, 'FusedTP', refuse_second)
    with pytest.warns(UserWarning, match='keeps the e3nn code'):
        calc = SevenNetCalculator('7net-0', device='mps')
    assert tabulated(calc) == [
        '0_convolution',
        '2_convolution',
        '3_convolution',
        '4_convolution',
    ]
    assert (
        mps.report(calc.model)['conv_radial_table'] == 4
        and mps.report(calc.model)['conv_e3nn'] == 1
    )
    assert calc.radial_knots == 501
    monkeypatch.setattr(mps_opt, 'FusedTP', real)
    monkeypatch.delattr(torch.mps, 'compile_shader')
    with pytest.warns(UserWarning, match='reference e3nn code'):
        calc = SevenNetCalculator('7net-0', device='mps')
    assert not tabulated(calc) and calc.radial_knots == 0


@needs_mps
def test_tables_and_chunking_go_together(monkeypatch):
    """SEVENN_MPS_RADIAL_CHUNK set: the default still tabulates every convolution
    (none chunked, no warning about the variable); radial_table=False gives the exact
    networks, chunked; the forces agree."""
    import warnings

    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable

    monkeypatch.delenv('SEVENN_MPS_RADIAL_TABLE', raising=False)
    monkeypatch.delenv('SEVENN_DISABLE_MPS', raising=False)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'on')
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        tab = SevenNetCalculator('7net-0', device='mps')
    assert not any('SEVENN_MPS_RADIAL_CHUNK' in str(x.message) for x in w)
    rep = mps.report(tab.model)
    assert tab.radial_knots == 501 and rep['conv_radial_table'] == 5
    assert rep.get('conv_radial_chunked', 0) == 0
    assert all(
        isinstance(tab.model._modules[f'{i}_convolution'].weight_nn, RadialTable)
        for i in range(5)
    )
    exact = SevenNetCalculator('7net-0', device='mps', radial_table=False)
    rep = mps.report(exact.model)
    assert 'conv_radial_table' not in rep and rep['conv_radial_chunked'] == 5
    f_tab, f_ex = _forces(tab), _forces(exact)
    tol = 1e-4 * max(1.0, float(f_ex.abs().max()))
    assert float((f_tab - f_ex).abs().max()) < tol


@needs_mps
def test_table_caches_follow_the_tensors_and_the_model():
    """The kernel layout of a table is rebuilt when coef is replaced or changed in
    place; knot coordinates are kept per model (its edge plan) and dropped after
    each call; disable() drops both."""
    from ase.build import bulk

    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import modules as mps_opt

    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)
    calcs = [
        SevenNetCalculator(
            _build(_config(), seed=s),
            file_type='model_instance',
            device='mps',
            radial_table=True,
            radial_knots=128,
        )
        for s in (0, 1)
    ]
    ref = []
    for c in calcs:
        a = at.copy()
        a.calc = c
        ref.append(a.get_forces().copy())
    assert abs(ref[0] - ref[1]).max() > 1e-3  # two different models
    for _ in range(2):  # alternating models: each one's own coordinates and rows
        for c, f in zip(calcs, ref):
            a = at.copy()
            a.calc = c
            assert abs(a.get_forces() - f).max() < 1e-5
            assert (
                '_table_coords' not in c.model._mps_plan.__dict__
            )  # dropped by finish()
    table = calcs[0].model._modules['0_convolution'].weight_nn
    rows = mps_opt._table_rows(table)
    assert mps_opt._table_rows(table) is rows
    table.coef.mul_(2.0)  # in place: new version
    assert torch.allclose(mps_opt._table_rows(table), 2 * rows)
    table.coef = table.coef / 2.0  # a new tensor
    assert torch.allclose(mps_opt._table_rows(table), rows)
    mps_opt.disable(calcs[0].model)
    assert '_mps_rows' not in table.__dict__


@needs_mps
def test_table_kernels_refuse_wrong_knot_inputs():
    from sevenn.mps.kernels import EdgePlan, TableUvu, table_coords

    _, K, idx, x, y, _ = _fused_convolution()
    plan = EdgePlan().get(idx, 4)
    tab = torch.randn(7, K.nw, 4, device='mps')
    r = torch.rand(4, device='mps') * 3
    kk, tt = table_coords(r, 0.0, 2.0, 7)
    with pytest.raises(ValueError, match='int32 knot intervals'):
        TableUvu.apply(x, y, r, tab, kk.long(), tt, 2.0, K, plan)
    with pytest.raises(ValueError, match='float32 of shape'):
        TableUvu.apply(x, y, r, tab, kk, tt[:3], 2.0, K, plan)


@needs_mps
def test_table_yw_chunk_bounds_the_32bit_check(monkeypatch):
    """The 32-bit check counts the y/w temporaries of one chunk of edges, not of the
    whole graph: with a 2^31 limit scaled down, a graph whose chunk fits passes
    and one whose single chunk does not stops with the error."""
    from sevenn.mps import kernels as mps_fused
    from sevenn.mps.kernels import EdgePlan, TableUvu, table_coords

    _, K, _, _, _, _ = _fused_convolution()
    N, E = 6, 64
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps')
    y = torch.randn(E, K.ny, device='mps')
    r = torch.rand(E, device='mps') * 3.8
    tab = torch.randn(7, K.nw, 4, device='mps')
    plan = EdgePlan().get(idx, N)
    kk, tt = table_coords(r, 0.0, 7 / 4.0, 7)
    real = mps_fused._check_int32
    limit = (
        16 * K.yrows * K.ny + 1
    )  # one chunk of 16 edges fits, the whole graph does not

    def scaled(where, *sizes):
        if max(sizes[-1:]) >= limit:
            raise RuntimeError(
                f'{where}: graph too large for the fused kernels (32-bit indices)'
            )
        return real(where, *sizes)

    monkeypatch.setattr(mps_fused, '_check_int32', scaled)
    monkeypatch.setattr(mps_fused, 'TABLE_YW_MIN_EDGES', 16)
    monkeypatch.setattr(mps_fused, 'TABLE_YW_BYTES', 1)
    TableUvu.apply(
        x, y, r, tab, kk, tt, 7 / 4.0, K, plan
    )  # chunks of 16 edges: passes
    monkeypatch.setattr(mps_fused, 'TABLE_YW_MIN_EDGES', 32)
    with pytest.raises(RuntimeError, match='32-bit'):
        TableUvu.apply(x, y, r, tab, kk, tt, 7 / 4.0, K, plan)


# ---- chunk values, default against explicit, rollback, caches, model-level
# Hessian ----


def _nacl(seed=4, n=2):
    from ase.build import bulk

    at = bulk('NaCl', 'rocksalt', a=5.63) * (n, n, n)
    at.rattle(0.1, seed=seed)
    return at


def _forces(calc, at=None):
    a = (at or _nacl()).copy()
    a.calc = calc
    return torch.tensor(a.get_forces())


@needs_mps
@pytest.mark.parametrize(
    'value, tables',
    [('', True), ('0', True), ('off', True), ('on', True), ('auto', True)],
)
def test_chunk_values_that_mean_off_keep_the_default_tables(
    value, tables, monkeypatch
):
    """Every value of SEVENN_MPS_RADIAL_CHUNK keeps the default tables, without a
    warning about the variable: chunking applies to what is not tabulated."""
    import warnings

    from sevenn.calculator import SevenNetCalculator

    monkeypatch.delenv('SEVENN_MPS_RADIAL_TABLE', raising=False)
    monkeypatch.delenv('SEVENN_DISABLE_MPS', raising=False)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', value)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        calc = SevenNetCalculator('7net-0', device='mps')
    chunk_warned = any('SEVENN_MPS_RADIAL_CHUNK' in str(x.message) for x in w)
    assert (calc.radial_knots == 501) == tables and not chunk_warned
    assert ('conv_radial_table' in mps.report(calc.model)) == tables


@needs_mps
def test_default_rule_equals_the_explicit_request_and_mixed_models_compute_right(
    monkeypatch,
):
    """The default (sevenn.mps.table.tabulate after enable) makes the same tables as
    radial_table=True, in eval mode and of the second-order class, with the same
    forces; a model with one convolution left on e3nn (exact network) gives the
    forces of the exact model, without edge padding."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import modules as mps_opt
    from sevenn.mps.table import RadialTableD2
    from sevenn.nn.radial_table import RadialTable

    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)
    at = _nacl(n=3)
    default = SevenNetCalculator('7net-0', device='mps')
    explicit = SevenNetCalculator('7net-0', device='mps', radial_table=True)
    exact = SevenNetCalculator('7net-0', device='mps', radial_table=False)
    t_default = [m for m in default.model.modules() if isinstance(m, RadialTable)]
    t_explicit = [m for m in explicit.model.modules() if isinstance(m, RadialTable)]
    assert len(t_default) == len(t_explicit) == 5
    for a, b in zip(t_default, t_explicit):
        assert type(a) is RadialTableD2 and not a.training
        assert (
            torch.equal(a.coef.cpu(), b.coef.cpu())
            and a.r0 == b.r0
            and a.inv_h == b.inv_h
        )
    f_def, f_exp, f_ex = (
        _forces(default, at),
        _forces(explicit, at),
        _forces(exact, at),
    )
    assert float((f_def - f_exp).abs().max()) < 1e-6
    assert float((f_def - f_ex).abs().max()) < 1e-4 * max(
        1.0, float(f_ex.abs().max())
    )
    real, seen = mps_opt.FusedTP, []

    def refuse_second(tp):
        seen.append(1)
        if len(seen) % 5 == 2:
            raise NotImplementedError('test: not taken')
        return real(tp)

    monkeypatch.setattr(mps_opt, 'FusedTP', refuse_second)
    with pytest.warns(UserWarning):
        mixed = SevenNetCalculator('7net-0', device='mps')
    assert (
        mps.report(mixed.model)['conv_radial_table'] == 4
        and mixed.model._mps.bucket == 0
    )
    assert not isinstance(
        mixed.model._modules['1_convolution'].weight_nn, RadialTable
    )
    f_mix = _forces(mixed, at)
    assert float((f_mix - f_ex).abs().max()) < 1e-4 * max(
        1.0, float(f_ex.abs().max())
    )
    # without padding too, the forward hook drops the knot coordinates of the call
    assert '_table_coords' not in mixed.model._mps_plan.__dict__


@needs_mps
def test_tabulate_restores_the_model_on_errors_and_skips_kernels_that_do_not_compile(
    monkeypatch,
):
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import kernels as mps_fused
    from sevenn.mps import table as mps_table
    from sevenn.mps.modules import FusedConvolution
    from sevenn.nn import radial_table
    from sevenn.nn.radial_table import RadialTable

    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)
    calc = SevenNetCalculator('7net-0', device='mps', radial_table=False)
    model = calc.model

    def fused_on_mps():
        convs = [m for n, m in model._modules.items() if n.endswith('_convolution')]
        return (
            all(isinstance(m, FusedConvolution) for m in convs)
            and next(model.parameters()).device.type == 'mps'
        )

    with pytest.raises(ValueError, match='radial_r_min'):
        mps_table.tabulate(model, None, -1.0)
    assert fused_on_mps() and not model.training

    def fail(*a, **k):
        raise RuntimeError('test: fit failed')

    monkeypatch.setattr(radial_table, 'tabulate_radial', fail)
    with pytest.raises(RuntimeError, match='fit failed'):
        mps_table.tabulate(model, None, 0.0)
    assert (
        fused_on_mps() and not model.training and model._mps.plan is model._mps_plan
    )
    monkeypatch.undo()
    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)
    lib = mps_fused._lib

    def no_table_kernels(src):
        if 'rt_cubic' in src:
            raise RuntimeError('test: table shader rejected')
        return lib(src)

    monkeypatch.setattr(mps_fused, '_lib', no_table_kernels)
    with pytest.warns(UserWarning, match='did not compile'):
        calc = SevenNetCalculator('7net-0', device='mps')
    assert calc.radial_knots == 0 and not any(
        isinstance(m, RadialTable) for m in calc.model.modules()
    )
    # asked for every convolution: one whose table kernels failed keeps its
    # exact network as the warning says, and the calculator still computes
    with pytest.warns(UserWarning, match='did not compile'):
        calc = SevenNetCalculator(
            _build(_config()),
            file_type='model_instance',
            device='mps',
            radial_table=True,
        )
    assert calc.radial_knots == 0 and not any(
        isinstance(m, RadialTable) for m in calc.model.modules()
    )
    assert torch.isfinite(_forces(calc)).all()


@needs_mps
def test_table_coordinates_once_per_call_and_the_model_stays_copyable(monkeypatch):
    """All convolutions of a call share one table_coords; the model's forward hook
    drops them after every call, also a direct model call with gradients, and the
    model can still be deep-copied (the plan keeps only a weak reference to r)."""
    import copy

    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import modules as mps_opt

    calc = SevenNetCalculator(
        _build(_config()),
        file_type='model_instance',
        device='mps',
        radial_table=True,
        radial_knots=128,
    )
    calls = []
    real = mps_opt.table_coords
    monkeypatch.setattr(
        mps_opt, 'table_coords', lambda *a: calls.append(1) or real(*a)
    )
    _forces(calc)
    assert len(calls) == 1
    out = _run(calc.model, _graph())  # a direct call, not through the calculator
    assert out and '_table_coords' not in calc.model._mps_plan.__dict__
    copy.deepcopy(calc.model)


def test_tabulated_model_instance_gets_second_derivatives():
    """A model tabulated with upstream's code before it reaches the calculator is
    converted too."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps.table import RadialTableD2
    from sevenn.nn.radial_table import RadialTable, tabulate_radial

    model = _build(_config())
    tabulate_radial(model, 64)
    assert all(
        type(m) is RadialTable for m in model.modules() if isinstance(m, RadialTable)
    )
    calc = SevenNetCalculator(model, file_type='model_instance', device='cpu')
    tables = [m for m in calc.model.modules() if isinstance(m, RadialTable)]
    assert len(tables) == 3 and all(type(m) is RadialTableD2 for m in tables)
    assert calc.radial_knots == 64  # what it has, not 0
    model = _build(_config())
    tabulate_radial(model, 64)
    with pytest.warns(UserWarning, match='already has radial tables'):
        calc = SevenNetCalculator(
            model, file_type='model_instance', device='cpu', radial_table=False
        )
    assert calc.radial_knots == 64


def test_calculator_copies_any_model_instance_before_tabulating():
    """radial_table=True leaves the caller's model exact also when the instance
    comes with the default file_type='checkpoint'; radial_knots=0 is refused, not
    replaced by the default."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable

    model = _build(_config())
    calc = SevenNetCalculator(
        model, device='cpu', radial_table=True, radial_knots=64
    )
    assert not any(isinstance(m, RadialTable) for m in model.modules())
    tables = [m for m in calc.model.modules() if isinstance(m, RadialTable)]
    assert len(tables) == 3 and calc.radial_knots == 64
    with pytest.raises(ValueError, match='at least 2'):
        SevenNetCalculator(
            _build(_config()), device='cpu', radial_table=True, radial_knots=0
        )


def _twice(x: torch.Tensor) -> torch.Tensor:
    return 2.0 * x


def test_model_instance_with_a_torchscript_function_is_copied():
    """With some PyTorch versions e3nn's spherical harmonics hold a TorchScript
    function, which copy.deepcopy refuses; the calculator's copy shares it."""
    import copy

    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable

    model = _build(_config())
    sph = model._modules['edge_embedding']
    sph.scripted = torch.jit.script(_twice)  # what such an e3nn module holds
    with pytest.raises(Exception, match='pickle'):
        copy.deepcopy(model)
    calc = SevenNetCalculator(
        model, file_type='model_instance', device='cpu', radial_table=True,
        radial_knots=64,
    )
    assert calc.model._modules['edge_embedding'].scripted is sph.scripted
    assert not any(isinstance(m, RadialTable) for m in model.modules())
    assert len([m for m in calc.model.modules() if isinstance(m, RadialTable)]) == 3


def test_radial_table_true_with_torchscript_is_refused(tmp_path):
    from sevenn.calculator import SevenNetCalculator
    from sevenn.scripts.deploy import deploy
    from sevenn.util import pretrained_name_to_path

    fname = str(tmp_path / '7net_0.pt')
    deploy(pretrained_name_to_path('7net-0_11July2024'), fname)
    with pytest.raises(ValueError, match='TorchScript'):
        SevenNetCalculator(
            fname, file_type='torchscript', device='cpu', radial_table=True
        )
    calc = SevenNetCalculator(fname, file_type='torchscript', device='cpu')
    assert calc.radial_knots == 0


def _double_graph():
    g = _graph()
    for k in list(g.keys()):
        v = g[k]
        if torch.is_tensor(v) and v.is_floating_point():
            g[k] = v.double()
    return g


def test_model_hessian_with_tables_equals_finite_differences(monkeypatch):
    from sevenn.nn.node_embedding import OnehotEmbedding

    one_hot = OnehotEmbedding.forward

    def one_hot64(
        self, data
    ):  # the embedding casts with .float(): float64 here, for finite differences
        data = one_hot(self, data)
        for k in (self.key_output, self.key_additional_output):
            if k is not None:
                data[k] = data[k].double()
        return data

    monkeypatch.setattr(OnehotEmbedding, 'forward', one_hot64)
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        _model_hessian_check()
    finally:
        torch.set_default_dtype(old)


def _model_hessian_check():
    """Whole model on the CPU in float64 with tables: the second derivative of the
    energy along a direction of the edge vectors (autograd, create_graph) equals
    finite differences of dE/d edge_vec with RadialTableD2, not with upstream's
    first-order table."""
    from sevenn.mps.table import second_order_tables
    from sevenn.nn.radial_table import tabulate_radial

    def model_with(d2):
        torch.manual_seed(0)
        m = _build(_config(bec=False, diel=False))
        m.set_is_batch_data(False)
        tabulate_radial(m, 64)
        if d2:
            second_order_tables(m)
        return m.double()

    g0 = (
        _double_graph()
    )  # takes the edge vectors as its input (forces from dE/d edge_vec)
    torch.manual_seed(1)
    u = torch.randn_like(g0[KEY.EDGE_VEC])

    def grad_e(m, dx, create):
        g = g0.clone()
        ev = (g0[KEY.EDGE_VEC] + dx * u).detach().requires_grad_(True)
        g[KEY.EDGE_VEC] = ev
        # train mode: the force head keeps its graph (create_graph), so E can be
        # differentiated again
        m.train()
        out = m(g)
        (ge,) = torch.autograd.grad(
            out[KEY.PRED_TOTAL_ENERGY].sum(), ev, create_graph=create
        )
        return ge, ev

    res = {}
    for d2 in (False, True):
        m = model_with(d2)
        ge, ev = grad_e(m, 0.0, True)
        (hu,) = torch.autograd.grad((ge * u).sum(), ev)
        eps = 1e-5
        gp, _ = grad_e(m, eps, False)
        gm, _ = grad_e(m, -eps, False)
        res[d2] = (float((hu * u).sum()), float(((gp - gm) * u).sum() / (2 * eps)))
    ad, fd = res[True]
    assert abs(ad - fd) < 1e-6 * max(1.0, abs(fd)), res
    up, fd_up = res[False]
    assert abs(up - fd_up) > 1e-4 * max(
        1.0, abs(fd_up)
    ), res  # upstream's table misses d2w/dr2


def test_off_grid_r_on_is_found():
    import warnings

    from sevenn.mps import table as mps_table

    def model(r_on, cutoff=5.0):
        cut = SimpleNamespace(r_on=r_on) if r_on is not None else SimpleNamespace()
        return SimpleNamespace(
            _modules={'edge_embedding': SimpleNamespace(cutoff_function=cut)},
            cutoff=cutoff,
        )

    assert mps_table.off_grid_r_on(model(4.5), 0.0, 501) is None
    assert mps_table.off_grid_r_on(model(4.456), 0.0, 501) == 4.456
    assert mps_table.off_grid_r_on(model(4.456), 0.0, 1251) is None  # 0.004 A
    assert mps_table.off_grid_r_on(model(None), 0.0, 501) is None
    assert mps_table.off_grid_r_on(model(4.456), 4.5, 51) is None  # below r_min
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert mps_table.step_knots(model(4.456), 0.0, warn=False) == 501


def _checkpoint_with_r_on(tmp_path, r_on):
    """7net-0 with its XPLOR r_on moved (same weights): a custom checkpoint."""
    from sevenn.util import pretrained_name_to_path

    cp = torch.load(
        pretrained_name_to_path('7net-0'), map_location='cpu', weights_only=False
    )
    cp['config']['cutoff_function'] = dict(
        cp['config']['cutoff_function'], cutoff_on=r_on
    )
    path = tmp_path / f'r_on_{r_on}.pth'
    torch.save(cp, path)
    return path


@needs_mps
def test_checkpoint_path_with_off_grid_r_on_keeps_the_exact_networks(
    tmp_path, monkeypatch
):
    """The implicit default on the Apple GPU for a checkpoint given as a path (str
    or pathlib): r_on on the 0.01 A grid gets the tables (7net-0's own r_on, 4.5
    A); r_on off it (4.456 A) keeps the exact networks, with a warning, as
    radial_table=False does. Asked for (radial_table=True), it tabulates and warns;
    radial_knots that put r_on on a knot tabulate without a warning."""
    import warnings

    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable
    from sevenn.util import pretrained_name_to_path

    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)

    def tables(calc):
        return sum(isinstance(m, RadialTable) for m in calc.model.modules())

    on_grid = pretrained_name_to_path('7net-0')
    for path in (str(on_grid), pathlib.Path(on_grid)):
        with warnings.catch_warnings():
            warnings.simplefilter('error', UserWarning)
            calc = SevenNetCalculator(path, device='mps')
        assert calc.radial_knots == 501 and tables(calc) == 5

    off = _checkpoint_with_r_on(tmp_path, 4.456)
    with pytest.warns(UserWarning, match='radial networks stay exact'):
        calc = SevenNetCalculator(off, device='mps')
    assert calc.radial_knots == 0 and tables(calc) == 0
    assert 'conv_radial_table' not in mps.report(calc.model)
    cut = calc.model._modules['edge_embedding'].cutoff_function
    assert abs(float(cut.r_on) - 4.456) < 1e-12
    exact = SevenNetCalculator(off, device='mps', radial_table=False)
    # the same networks and kernels: float32 run-to-run differences only (6e-8)
    assert float((_forces(calc) - _forces(exact)).abs().max()) < 1e-6

    with pytest.warns(UserWarning, match='not on a knot'):
        calc = SevenNetCalculator(str(off), device='mps', radial_table=True)
    assert calc.radial_knots == 501 and tables(calc) == 5
    # 1251 knots: a 0.004 A step, r_on = 4.456 is knot 1114
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        calc = SevenNetCalculator(off, device='mps', radial_knots=1251)
    assert calc.radial_knots == 1251 and tables(calc) == 5


def test_kernel_tables_get_second_derivatives_off_cuda():
    """A table made with kernel=True (upstream's CuPy path) off CUDA runs
    upstream's first-order _Hermite; second_order_tables converts it too, and its
    second derivatives then equal those of a kernel=False table. On CUDA its
    kernels refuse create_graph (checked on the backward alone: no CuPy here)."""
    from sevenn.nn.radial_table import RadialTable
    from sevenn.nn.radial_table_d2 import (
        RadialTableD2,
        _HermiteKernelD1,
        second_order_tables,
    )

    torch.manual_seed(0)
    knots, W, r0, r1 = 17, 5, 0.5, 4.5
    h = (r1 - r0) / (knots - 1)
    coef = torch.randn(knots - 1, 4, W, dtype=torch.float64)
    tabs = torch.nn.ModuleList(
        [RadialTable(coef, r0, h, kernel=True), RadialTable(coef, r0, h)]
    )
    r = torch.tensor([0.2, 0.93, 2.9, 4.6], dtype=torch.float64, requires_grad=True)
    g = torch.randn(r.shape[0], W, dtype=torch.float64)
    H_before, _ = _hessian_diagonal(tabs[0], r, g)
    assert second_order_tables(tabs) == 2
    assert all(type(m) is RadialTableD2 for m in tabs) and tabs[0].kernel
    H_kernel, _ = _hessian_diagonal(tabs[0], r, g)
    H_plain, _ = _hessian_diagonal(tabs[1], r, g)
    assert torch.equal(H_kernel, H_plain)
    assert not torch.allclose(H_before, H_plain, rtol=1e-3)
    with torch.enable_grad(), pytest.raises(RuntimeError, match='first derivatives'):
        _HermiteKernelD1.backward(None, torch.zeros(1, W))


def test_calculator_converts_a_kernel_table_instance():
    from sevenn.calculator import SevenNetCalculator
    from sevenn.nn.radial_table import RadialTable, tabulate_radial
    from sevenn.nn.radial_table_d2 import RadialTableD2

    model = _build(_config())
    tabulate_radial(model, 64, kernel=True)
    calc = SevenNetCalculator(model, file_type='model_instance', device='cpu')
    tables = [m for m in calc.model.modules() if isinstance(m, RadialTable)]
    assert len(tables) == 3
    assert all(type(m) is RadialTableD2 and m.kernel for m in tables)


def _radial_state(model):
    from sevenn.nn.radial_table import _convolutions

    return [
        (
            name,
            conv.weight_nn,
            conv.key_weight_input,
            conv.__dict__.get('denominator_folded', 'absent'),
        )
        for name, conv in _convolutions(model)
    ]


def test_failed_fit_leaves_every_radial_network_as_it_was(monkeypatch):
    """Upstream's tabulate_radial fails at the second convolution: through
    tabulate_radial_atomic no convolution keeps a table, and the denominator flag
    set before the failed fit is put back (also when the attribute was absent, as
    in pickles older than it); the model computes as before."""
    from sevenn.nn import radial_table
    from sevenn.nn.radial_table import RadialTable
    from sevenn.nn.radial_table_d2 import tabulate_radial_atomic

    model = _build(_config())
    model.set_is_batch_data(False)
    convs = dict(radial_table._convolutions(model))
    del convs['1_convolution'].__dict__['denominator_folded']  # an old pickle
    before = _radial_state(model)
    assert [s[3] for s in before] == [False, 'absent', False]
    real, calls = radial_table._table, []

    def fail_second(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('test: fit failed')
        return real(*a, **k)

    monkeypatch.setattr(radial_table, '_table', fail_second)
    with pytest.raises(RuntimeError, match='fit failed'):
        tabulate_radial_atomic(model, 64, 0.0)
    after = _radial_state(model)
    assert [(n, k, f) for n, _, k, f in after] == [
        (n, k, f) for n, _, k, f in before
    ]
    assert all(a[1] is b[1] for a, b in zip(after, before))
    assert not any(isinstance(m, RadialTable) for m in model.modules())
    monkeypatch.undo()
    assert tabulate_radial_atomic(model, 64, 0.0) == list(convs)
    # upstream reads an absent flag as folded and leaves it absent
    flags = [c.__dict__.get('denominator_folded', 'absent') for c in convs.values()]
    assert flags == [True, 'absent', True]


@needs_mps
def test_failed_fit_on_the_apple_gpu_leaves_the_model_as_it_was(monkeypatch):
    """sevenn.mps.table.tabulate with a fit that fails part way: the model is back
    on the Apple GPU, switched, with its exact networks, and gives the forces it
    gave before."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import table as mps_table
    from sevenn.nn import radial_table
    from sevenn.nn.radial_table import RadialTable

    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)
    calc = SevenNetCalculator('7net-0', device='mps', radial_table=False)
    f0 = _forces(calc)
    before = _radial_state(calc.model)
    real, calls = radial_table._table, []

    def fail_third(*a, **k):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('test: fit failed')
        return real(*a, **k)

    monkeypatch.setattr(radial_table, '_table', fail_third)
    with pytest.raises(RuntimeError, match='fit failed'):
        mps_table.tabulate(calc.model, None, 0.0)
    assert len(calls) == 3
    after = _radial_state(calc.model)
    assert [(n, k, f) for n, _, k, f in after] == [
        (n, k, f) for n, _, k, f in before
    ]
    assert not any(isinstance(m, RadialTable) for m in calc.model.modules())
    assert mps.report(calc.model)['conv_fused'] == 5
    assert float((_forces(calc) - f0).abs().max()) < 1e-6


@needs_mps
def test_knot_coordinates_dropped_after_a_forward_that_raised(monkeypatch):
    """A call that raises after the knot coordinates were made (here in the table
    kernels) leaves none in the edge plan; the next call computes as before."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import modules as mps_opt

    calc = SevenNetCalculator(
        _build(_config()),
        file_type='model_instance',
        device='mps',
        radial_table=True,
        radial_knots=128,
    )
    f0 = _forces(calc)
    graph = _graph()
    ref = _run(calc.model, graph)

    class Broken:
        @staticmethod
        def apply(*a):
            raise RuntimeError('test: kernel failed')

    monkeypatch.setattr(mps_opt, 'TableUvu', Broken)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='kernel failed'):
            _run(calc.model, graph)
        assert '_table_coords' not in calc.model._mps_plan.__dict__
    monkeypatch.undo()
    _close(ref, _run(calc.model, graph))
    assert float((_forces(calc) - f0).abs().max()) < 1e-6


@needs_mps
def test_table_shaders_failing_for_one_convolution(monkeypatch):
    """The table kernels compile for some convolutions and not for one: by
    default that one keeps its exact network (warned), the others get tables, and
    the forces match the exact model."""
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import kernels as mps_fused
    from sevenn.nn.radial_table import RadialTable

    for k in (
        'SEVENN_MPS_RADIAL_TABLE',
        'SEVENN_DISABLE_MPS',
        'SEVENN_MPS_RADIAL_CHUNK',
    ):
        monkeypatch.delenv(k, raising=False)
    exact = SevenNetCalculator('7net-0', device='mps', radial_table=False)
    lib, seen = mps_fused._lib, []

    def second_table_shader_fails(src):
        if 'rt_cubic' in src:
            seen.append(1)
            if len(seen) == 2:  # the second convolution tabulate() compiles
                raise RuntimeError('test: table shader rejected')
        return lib(src)

    monkeypatch.setattr(mps_fused, '_lib', second_table_shader_fails)
    with pytest.warns(UserWarning, match='1_convolution keeps its exact'):
        calc = SevenNetCalculator('7net-0', device='mps')
    tabulated = [
        n
        for n, m in calc.model._modules.items()
        if n.endswith('_convolution') and isinstance(m.weight_nn, RadialTable)
    ]
    assert tabulated == [
        '0_convolution',
        '2_convolution',
        '3_convolution',
        '4_convolution',
    ]
    assert calc.radial_knots == 501
    assert mps.report(calc.model)['conv_radial_table'] == 4
    f_ex, f = _forces(exact), _forces(calc)
    assert float((f - f_ex).abs().max()) < 1e-4 * max(1.0, float(f_ex.abs().max()))
