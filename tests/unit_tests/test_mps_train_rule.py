"""Train mode of the fused node layers: a dense matrix rebuilt at each call above
TRAIN_DENSE_MAX entries keeps e3nn's own code (sevenn/mps/modules.py). Skipped where
no Apple GPU exists: a skip is not a pass."""

import pytest
import torch

import sevenn._keys as KEY
from sevenn.mps.modules import mps_torch_supported

needs_mps = pytest.mark.skipif(
    not (
        torch.backends.mps.is_available()
        and mps_torch_supported()
        and hasattr(torch.mps, 'compile_shader')
    ),
    reason='needs an Apple GPU and torch.mps.compile_shader',
)


def _grads(model, graph):
    out = model(graph.clone().to('mps'))
    (
        out[KEY.PRED_FORCE].pow(2).mean() + out[KEY.PRED_TOTAL_ENERGY].pow(2).mean()
    ).backward()
    return {
        n: p.grad.detach().cpu()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


@needs_mps
@pytest.mark.parametrize('limit', [None, 0])
def test_large_node_matrices_train_with_e3nn_and_equal_it(limit, monkeypatch):
    from test_mps import _build, _config, _e3nn_on_gpu, _graph

    from sevenn.mps import modules as mps_opt

    if limit is not None:  # every node layer counts as large
        monkeypatch.setattr(mps_opt, 'TRAIN_DENSE_MAX', limit)
    graph = _graph()
    ref = _e3nn_on_gpu(_build(_config()))
    model = _e3nn_on_gpu(_build(_config()))
    for m in (ref, model):
        m.set_is_batch_data(False)
        m.train()
    mps_opt.enable(model)
    want, got = _grads(ref, graph), _grads(model, graph)
    node = [
        m
        for m in model.modules()
        if isinstance(m, (mps_opt.FusedLinear, mps_opt.FusedSelfConnection))
        and '_train' in m.__dict__
    ]
    assert node, 'no fused node layer ran in train mode'
    dense = [m._train is not None for m in node]
    # the small test model is below the limit, so dense everywhere; limit 0: e3nn
    assert all(dense) if limit is None else not any(dense)
    assert want.keys() == got.keys()
    for n in want:
        scale = max(float(want[n].abs().max()), 1e-3)
        assert float((want[n] - got[n]).abs().max()) < 1e-4 * scale, n
    # eval after training rebuilds the kernel tables of the e3nn-trained layers too
    model.eval()
    ref.eval()
    e_ref = ref(graph.clone().to('mps'))[KEY.PRED_TOTAL_ENERGY].detach()
    e_got = model(graph.clone().to('mps'))[KEY.PRED_TOTAL_ENERGY].detach()
    assert float((e_ref - e_got).abs().max()) < 1e-4 * max(
        float(e_ref.abs().max()), 1.0
    )
