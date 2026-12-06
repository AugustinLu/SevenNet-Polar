"""Opt-in chunked radial weights (sevenn/mps/chunked.py, SEVENN_MPS_RADIAL_CHUNK)."""

import pytest
import torch
from test_mps import _close, _fused_convolution, _graph, _model, _run, needs_mps


@needs_mps
@pytest.mark.parametrize('chunk', [1, 7, 37])
def test_chunked_function_equals_the_fused_convolution(chunk):
    """Values and first derivatives to x, y, h and W against FusedUvu(x, y, h W) on
    one plan."""
    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps.kernels import EdgeCsr, EdgePlan, FusedUvu

    _, K, _, _, _, _ = _fused_convolution()
    torch.manual_seed(3)
    N, E = 6, 37
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps', requires_grad=True)
    h = torch.randn(E, 64, device='mps', requires_grad=True)
    W = torch.randn(64, K.nw, device='mps', requires_grad=True)
    gout = torch.randn(N, K.nout, device='mps')
    ref = FusedUvu.apply(x, y, h @ W, K, EdgePlan().get(idx, N))
    g_ref = torch.autograd.grad(ref, (x, y, h, W), gout)
    plans = mps_chunked._chunk_plans(idx, EdgeCsr(idx, N), N, E, chunk, K)
    assert len(plans) == -(-E // chunk)
    out = mps_chunked._ChunkedUvu.apply(
        x, y, h, W, K, plans, mps_chunked._grad_node(W)
    )
    g = torch.autograd.grad(out, (x, y, h, W), gout)
    _close({'o': ref.detach().cpu()}, {'o': out.detach().cpu()}, rel=1e-5)
    _close(
        {i: a.cpu() for i, a in enumerate(g_ref)},
        {i: a.cpu() for i, a in enumerate(g)},
        rel=1e-5,
    )
    with pytest.raises(RuntimeError, match='first derivatives only'):
        out = mps_chunked._ChunkedUvu.apply(x, y, h, W, K, plans, None)
        torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)


def _spy_chunked(monkeypatch, calls):
    """Record the number of chunks of every call of either chunked function."""
    from sevenn.mps import chunked as mps_chunked

    for cls, i in ((mps_chunked._ChunkedUvu, 5), (mps_chunked._ChunkedUvuNet, 4)):
        apply = cls.apply
        monkeypatch.setattr(
            cls,
            'apply',
            lambda *a, _apply=apply, _i=i: calls.append(len(a[_i])) or _apply(*a),
        )


@needs_mps
@pytest.mark.parametrize('parts', ['all', 'conv+linear+selfconn+gate'])
@pytest.mark.parametrize('whole', [True, False])
def test_chunked_model_equals_the_unchunked_model(parts, whole, monkeypatch):
    """A whole Polar model (energy, forces, stress, Z*, dielectric tensor) with
    chunks of 20 edges, with the radial kernels and with e3nn's radial network;
    disable() restores the usual convolution. (Direct models apply a field in the
    calculator, not in the model.)"""
    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps import modules as mps_opt

    model, graph = _model(), _graph()
    mps_opt.enable(model, parts)
    ref = _run(model, graph)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', '20')
    report = mps_opt.enable(model, parts)
    assert report['conv_radial_chunked'] == report['conv_fused'] > 0
    monkeypatch.setattr(mps_chunked.ChunkedConvolution, 'whole_network', whole)
    calls = []
    _spy_chunked(monkeypatch, calls)
    out = _run(model, graph)
    assert calls and min(calls) > 1  # every convolution ran in several chunks
    _close(ref, out)
    mps_opt.disable(model)
    assert not any(
        isinstance(m, mps_chunked.ChunkedConvolution) for m in model.modules()
    )


@needs_mps
def test_chunked_model_keeps_the_usual_path_in_train_mode(monkeypatch):
    from sevenn.mps import modules as mps_opt

    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', '20')
    model, graph = _model(), _graph()
    mps_opt.enable(model)
    calls = []
    _spy_chunked(monkeypatch, calls)
    model.train()
    _run(model, graph)
    assert not calls


@pytest.mark.parametrize(
    'value, chunk',
    [('', 0), ('0', 0), ('off', 0), ('on', 32769), ('65536', 65536), ('auto', -1)],
)
def test_chunk_size_from_the_environment(value, chunk, monkeypatch):
    from sevenn.mps import chunked as mps_chunked

    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', value)
    assert mps_chunked.chunk_from_env() == chunk


@pytest.mark.parametrize('value', ['yes', '-5', '1.5'])
def test_unknown_chunk_size_is_an_error(value, monkeypatch):
    from sevenn.mps import chunked as mps_chunked

    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', value)
    with pytest.raises(ValueError, match='SEVENN_MPS_RADIAL_CHUNK'):
        mps_chunked.chunk_from_env()


@needs_mps
def test_chunked_calculator_equals_the_unchunked_calculator(monkeypatch):
    """Through the calculator, which pads the edges to a multiple of 256 (pad edges
    are left out of the chunks)."""
    from ase.build import bulk
    from test_mps import _build, _config

    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import chunked as mps_chunked

    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)
    res = []
    monkeypatch.setattr(mps_chunked, 'MIN_AUTO_CHUNK', 100)
    monkeypatch.setenv(
        'SEVENN_MPS_RADIAL_KEEP', '0'
    )  # auto: every convolution chunked, in chunks of 100 edges
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK_BUDGET', '0')
    seen = []  # the chunk plans of each call (dropped from the graph's cache after)
    real_chunk_plans = mps_chunked._chunk_plans
    monkeypatch.setattr(
        mps_chunked,
        '_chunk_plans',
        lambda *a: seen.append(real_chunk_plans(*a)) or seen[-1],
    )
    for env in ('', '100', 'auto'):
        monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', env)
        calc = SevenNetCalculator(
            _build(_config()), file_type='model_instance', device='mps'
        )
        a = at.copy()
        a.calc = calc
        res.append(
            {
                'e': torch.tensor([a.get_potential_energy()]),
                'f': torch.tensor(a.get_forces()),
                's': torch.tensor(a.get_stress()),
            }
        )
        n = sum(
            isinstance(m, mps_chunked.ChunkedConvolution)
            for m in calc.model.modules()
        )
        assert n == (3 if env else 0)
        if env:  # the chunks end at the last real edge, before the pad edges
            plan = calc.model._mps_plan.last
            assert seen[-1][-1][1] == plan.num_real < plan.num_edges
            assert not plan.cache  # dropped after the call
    _close(res[0], res[1])
    _close(res[0], res[2])


@needs_mps
@pytest.mark.parametrize('chunk', [1, 7, 37])
@pytest.mark.parametrize('fused_radial', [True, False])
def test_whole_network_chunks_equal_the_plain_network(chunk, fused_radial):
    """The whole radial network per chunk (only the basis kept per edge): values and
    first derivatives to x, y, the basis and every layer's weights against
    FusedUvu(x, y, net(basis)), with the Metal radial kernels and with e3nn's
    FullyConnectedNet."""
    from e3nn.nn import FullyConnectedNet

    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps import radial as mps_radial
    from sevenn.mps.kernels import EdgeCsr, EdgePlan, FusedUvu

    _, K, _, _, _, _ = _fused_convolution()
    torch.manual_seed(4)
    N, E = 6, 37
    net = FullyConnectedNet([8, 64, 64, K.nw], torch.nn.functional.silu).to('mps')
    if fused_radial:
        net.__class__ = mps_radial.FusedRadial
        net._build()
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps', requires_grad=True)
    basis = torch.randn(E, 8, device='mps', requires_grad=True)
    gout = torch.randn(N, K.nout, device='mps')
    params = list(net.parameters())
    ref = FusedUvu.apply(x, y, net(basis), K, EdgePlan().get(idx, N))
    g_ref = torch.autograd.grad(ref, [x, y, basis] + params, gout)
    plans = mps_chunked._chunk_plans(idx, EdgeCsr(idx, N), N, E, chunk, K)
    Ws, cs = mps_chunked.radial_layers(net)
    out = mps_chunked._ChunkedUvuNet.apply(
        x, y, basis, K, plans, cs, [mps_radial._grad_node(W) for W in Ws], *Ws
    )
    g = torch.autograd.grad(out, [x, y, basis] + params, gout)
    _close({'o': ref.detach().cpu()}, {'o': out.detach().cpu()}, rel=1e-5)
    _close(
        {i: a.cpu() for i, a in enumerate(g_ref)},
        {i: a.cpu() for i, a in enumerate(g)},
        rel=1e-5,
    )


@needs_mps
@pytest.mark.parametrize('budget', ['large', 'zero', 'first', 'one'])
def test_auto_mode_chunks_what_the_budget_does_not_hold(budget, monkeypatch):
    """SEVENN_MPS_RADIAL_CHUNK=auto: convolutions run the usual path in order while
    their radial tensors fit in the call's budget, the rest in chunks of budget /
    bytes per edge (here at least 20 edges); same results either way, and the budget
    is reset at every call."""
    import sevenn._keys as KEY
    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps import modules as mps_opt

    model, graph = _model(), _graph()
    mps_opt.enable(model)
    ref = _run(model, graph)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'auto')
    n_conv = mps_opt.enable(model)['conv_radial_chunked']
    convs = [
        m for m in model.modules() if isinstance(m, mps_chunked.ChunkedConvolution)
    ]
    assert n_conv == len(convs) > 1
    assert all(m.auto for m in convs) and [m.first for m in convs] == [True] + [
        False
    ] * (n_conv - 1)
    n_edge = graph[KEY.EDGE_IDX].shape[1]
    per_edge = [mps_chunked._bytes_per_edge(m.weight_nn) for m in convs]
    assert per_edge[1] > per_edge[0]
    # 'one': room for the widest convolution alone; the first one fits, then the
    # budget is used up, and the others are chunked even though each of them would
    # fit in the whole budget (one chunk of all edges)
    b, expect = {
        'large': (10**12, 0),
        'zero': (0, n_conv),
        'first': (per_edge[0] * n_edge, n_conv - 1),
        'one': (max(per_edge) * n_edge, n_conv - 1),
    }[budget]
    monkeypatch.setattr(mps_chunked, 'keep_budget', lambda: b)
    monkeypatch.setattr(mps_chunked, 'chunk_budget', lambda: b)
    monkeypatch.setattr(mps_chunked, 'MIN_AUTO_CHUNK', 20)
    calls = []
    _spy_chunked(monkeypatch, calls)
    for _ in range(2):  # the budget is reset at every call
        calls.clear()
        out = _run(model, graph)
        assert len(calls) == expect
        if budget == 'zero':
            assert min(calls) == -(-n_edge // 20)  # chunks of MIN_AUTO_CHUNK edges
        if budget == 'one':
            assert (
                calls == [1] * expect
            )  # one chunk of all edges: only the basis is kept
        _close(ref, out)


@pytest.mark.parametrize('value', ['2', '-0.1', 'half'])
def test_unknown_keep_budget_is_an_error(value, monkeypatch):
    from sevenn.mps import chunked as mps_chunked

    monkeypatch.setenv('SEVENN_MPS_RADIAL_KEEP', value)
    with pytest.raises(ValueError, match='SEVENN_MPS_RADIAL_KEEP'):
        mps_chunked.keep_budget()


@needs_mps
def test_keep_budget_is_a_fraction_of_the_recommended_memory_and_of_the_watermark(
    monkeypatch,
):
    from sevenn.mps import chunked as mps_chunked

    rec = torch.mps.recommended_max_memory()
    monkeypatch.delenv('SEVENN_MPS_RADIAL_KEEP', raising=False)
    monkeypatch.delenv('PYTORCH_MPS_HIGH_WATERMARK_RATIO', raising=False)
    assert mps_chunked.keep_budget() == int(0.1 * rec)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_KEEP', '0.2')
    assert mps_chunked.keep_budget() == int(0.2 * rec)
    monkeypatch.delenv('SEVENN_MPS_RADIAL_CHUNK_BUDGET', raising=False)
    assert mps_chunked.chunk_budget() == int(
        0.05 * rec
    )  # separate from the keep budget
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK_BUDGET', '0.02')
    for ratio, scale in (('0.5', 0.5), ('0.0', 1.0), ('1.5', 1.0), ('x', 1.0)):
        monkeypatch.setenv('PYTORCH_MPS_HIGH_WATERMARK_RATIO', ratio)
        assert mps_chunked.keep_budget() == int(0.2 * scale * rec)
        assert mps_chunked.chunk_budget() == int(0.02 * scale * rec)


@needs_mps
@pytest.mark.parametrize(
    'env', ['SEVENN_MPS_RADIAL_KEEP', 'SEVENN_MPS_RADIAL_CHUNK_BUDGET']
)
def test_invalid_keep_budget_fails_at_enable(env, monkeypatch):
    from sevenn.mps import modules as mps_opt

    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'auto')
    monkeypatch.setenv(env, '5')
    with pytest.raises(ValueError, match=env):
        mps_opt.enable(_model())


@needs_mps
def test_auto_chunk_size_follows_the_chunk_budget_not_the_keep_budget(monkeypatch):
    """Keep budget 0: every convolution chunked; the chunks are sized by the chunk
    budget alone."""
    import sevenn._keys as KEY
    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps import modules as mps_opt

    model, graph = _model(), _graph()
    mps_opt.enable(model)
    ref = _run(model, graph)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'auto')
    n_conv = mps_opt.enable(model)['conv_radial_chunked']
    convs = [
        m for m in model.modules() if isinstance(m, mps_chunked.ChunkedConvolution)
    ]
    n_edge = graph[KEY.EDGE_IDX].shape[1]
    widest = max(mps_chunked._bytes_per_edge(m.weight_nn) for m in convs)
    monkeypatch.setattr(mps_chunked, 'MIN_AUTO_CHUNK', 20)
    monkeypatch.setattr(mps_chunked, 'keep_budget', lambda: 0)
    for chunk_bytes, n_chunks in ((10**12, 1), (widest * 40, -(-n_edge // 40))):
        monkeypatch.setattr(mps_chunked, 'chunk_budget', lambda b=chunk_bytes: b)
        calls = []
        _spy_chunked(monkeypatch, calls)
        out = _run(model, graph)
        assert (
            len(calls) == n_conv and max(calls) == n_chunks
        )  # the widest convolution has the smallest chunks
        _close(ref, out)


def test_chunk_plans_check_the_32_bit_limit_of_every_convolution():
    """The plans of one chunk size are shared by the convolutions of a call; the
    index check is not."""
    from types import SimpleNamespace

    from sevenn.mps import chunked as mps_chunked

    idx = torch.zeros(2, 10, dtype=torch.int64)
    small = SimpleNamespace(yrows=1, ny=1, nw=8, nx=8, nout=8)
    wide = SimpleNamespace(yrows=1, ny=1, nw=2**31 // 5 + 1, nx=8, nout=8)
    # plans of this graph and chunk size, as built by an earlier convolution
    csr = SimpleNamespace(cache={('chunks', 5, 10): ['cached']})
    assert mps_chunked._chunk_plans(idx, csr, 4, 10, 5, small) == ['cached']
    with pytest.raises(RuntimeError, match='32-bit'):
        mps_chunked._chunk_plans(idx, csr, 4, 10, 5, wide)


@needs_mps
def test_whole_network_chunks_refuse_create_graph():
    """The default (whole-network) chunked function gives first derivatives only,
    like the last-layer one."""
    from e3nn.nn import FullyConnectedNet

    from sevenn.mps import chunked as mps_chunked
    from sevenn.mps import radial as mps_radial
    from sevenn.mps.kernels import EdgeCsr

    _, K, _, _, _, _ = _fused_convolution()
    N, E = 6, 37
    net = FullyConnectedNet([8, 64, 64, K.nw], torch.nn.functional.silu).to('mps')
    idx = torch.randint(0, N, (2, E), device='mps')
    x = torch.randn(N, K.nx, device='mps', requires_grad=True)
    y = torch.randn(E, K.ny, device='mps')
    basis = torch.randn(E, 8, device='mps')
    plans = mps_chunked._chunk_plans(idx, EdgeCsr(idx, N), N, E, 7, K)
    Ws, cs = mps_chunked.radial_layers(net)
    out = mps_chunked._ChunkedUvuNet.apply(
        x, y, basis, K, plans, cs, [mps_radial._grad_node(W) for W in Ws], *Ws
    )
    with pytest.raises(RuntimeError, match='first derivatives only'):
        torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)


@needs_mps
def test_auto_budget_counts_the_pad_edges(monkeypatch):
    """The usual path runs the radial network on the pad edges too: a budget that
    holds the first convolution's real edges but not its padded ones must chunk it
    (calculator, edges padded to a multiple of 256)."""
    from ase.build import bulk
    from test_mps import _build, _config

    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import chunked as mps_chunked

    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'auto')
    calc = SevenNetCalculator(
        _build(_config()), file_type='model_instance', device='mps'
    )
    convs = [
        m
        for m in calc.model.modules()
        if isinstance(m, mps_chunked.ChunkedConvolution)
    ]
    monkeypatch.setattr(mps_chunked, 'keep_budget', lambda: 10**12)
    a = at.copy()
    a.calc = calc
    ref = a.get_forces().copy()
    plan = calc.model._mps_plan.last
    assert plan.num_real < plan.num_edges
    first = mps_chunked._bytes_per_edge(convs[0].weight_nn)
    monkeypatch.setattr(
        mps_chunked, 'keep_budget', lambda: first * int(plan.num_real)
    )  # real edges only
    monkeypatch.setattr(mps_chunked, 'MIN_AUTO_CHUNK', 50)
    calls = []
    _spy_chunked(monkeypatch, calls)
    calc.reset()  # same positions: without a reset ASE returns the cached forces
    a = at.copy()
    a.calc = calc
    out = a.get_forces()
    assert len(calls) == len(
        convs
    )  # the first convolution does not fit with its pad edges: all chunked
    _close({'f': torch.tensor(ref)}, {'f': torch.tensor(out)})


@needs_mps
def test_auto_budget_belongs_to_each_call(monkeypatch):
    """A call made inside another (here an empty graph, from a hook before the
    second convolution) starts its own budget and leaves the outer call's alone:
    the outer call still chunks its second and third convolutions. A process-wide
    budget, refilled by the inner call, would let the second one run unchunked."""
    from ase import Atoms
    from ase.build import bulk
    from test_mps import _build, _config

    import sevenn.train.dataload as dl
    from sevenn.atom_graph_data import AtomGraphData
    from sevenn.calculator import SevenNetCalculator
    from sevenn.mps import chunked as mps_chunked

    at = bulk('NaCl', 'rocksalt', a=5.63) * (2, 2, 2)
    at.rattle(0.1, seed=4)
    monkeypatch.setenv('SEVENN_MPS_RADIAL_CHUNK', 'auto')
    calc = SevenNetCalculator(
        _build(_config()), file_type='model_instance', device='mps'
    )
    convs = [
        m
        for m in calc.model.modules()
        if isinstance(m, mps_chunked.ChunkedConvolution)
    ]
    monkeypatch.setattr(mps_chunked, 'keep_budget', lambda: 10**12)
    a = at.copy()
    a.calc = calc
    ref = a.get_forces().copy()
    n_edges = calc.model._mps_plan.last.num_edges
    kept = [mps_chunked._bytes_per_edge(c.weight_nn) * n_edges for c in convs]
    assert len(kept) == 3 and kept[0] < kept[1] < kept[2]
    # the first convolution fits, then too little is left for the other two; a
    # budget refilled before the second one would hold the second one
    monkeypatch.setattr(mps_chunked, 'keep_budget', lambda: kept[1])
    monkeypatch.setattr(mps_chunked, 'MIN_AUTO_CHUNK', 50)
    far = Atoms('NaCl', positions=[[0, 0, 0], [15, 15, 15]], cell=[30] * 3, pbc=True)
    empty = AtomGraphData.from_numpy_dict(dl.unlabeled_atoms_to_graph(far, 4.0))
    assert empty['edge_index'].shape[1] == 0
    inner = []

    def nested(module, args):
        if not inner:
            inner.append(None)  # once: the inner call passes this hook too
            inner[0] = calc.model(empty.clone().to('mps'))

    handle = convs[1].register_forward_pre_hook(nested)
    calls = []
    _spy_chunked(monkeypatch, calls)
    calc.reset()
    try:
        a = at.copy()
        a.calc = calc
        out = a.get_forces()
    finally:
        handle.remove()
    assert inner[0] is not None and len(calls) == 2
    _close({'f': torch.tensor(ref)}, {'f': torch.tensor(out)})
