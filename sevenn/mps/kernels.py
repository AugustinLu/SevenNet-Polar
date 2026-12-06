"""Fused Metal kernels for SevenNet on the Apple GPU. The first part is the 'uvu'
convolution:

    out[n, ou] = sum_{e: dst(e)=n} sum_terms w[e, p, u] * g * x[src(e), iu] * y[e, j]

is evaluated in one compute kernel, gathering included, so no per-edge message tensor
exists. The forward pass reads x, y, w and writes a node tensor; the backward pass
also writes the per-edge gradients of y and w. That is the point on this hardware,
where the work is limited by memory traffic and by registers, not by arithmetic. MSL
source is generated per convolution with the coefficients inline.

Derivatives are hand written. The product is linear in each of x, y, w and the
incoming gradient, so every derivative of the backward pass is a sum of the same
three kernels with arguments swapped. In force training the backward of the first
backward runs as three fused kernels, one per output, each summing its branches and
reading the shared inputs once; under create_graph the same derivatives come from the
composition of the first-order kernels, each an autograd function whose backward
calls the others, so derivatives exist to any order. Each keeps only its inputs. The
linear and gate kernels further down have first derivatives only.

Three techniques here follow LunaTP (Y. Zhou et al., arXiv:2610.18393): path groups,
so that a thread keeps only the accumulators of a few paths (kernel_layout); the
fused second order (generate_msl with tangents); and the sum of the y gradient over
channels inside a SIMD group. They were written independently for Metal; no code of
LunaEquivariance (BSD-3-Clause) is included. The rest of the design is independent of
it. See THIRD_PARTY_NOTICES.md.

The coefficients g are read off the e3nn module itself by probing it (see probe_cg),
so every normalisation of e3nn is reproduced. Threads own their output row (node,
channel, path group) or edge; nothing is written by two threads, so a kernel gives
the same bits for the same inputs and edge order, and needs no atomics. The rest of
the model runs PyTorch operations, which need not be bitwise reproducible on the GPU.

"""

import copy
import threading
from typing import Dict, List, Optional

import numpy as np
import torch
from e3nn import o3

_libs: Dict[str, object] = {}


def _check_int32(where: str, *sizes: int) -> None:
    """The kernels index buffers with 32-bit integers."""
    if max(sizes) >= 2**31:
        raise RuntimeError(
            f'{where}: graph too large for the fused kernels (32-bit indices); '
            f'SEVENN_DISABLE_MPS=1 runs the reference e3nn code'
        )


def _check_inputs(where: str, *checks) -> None:
    """Kernels read raw buffers with no bounds checks, so each (tensor, shape) must
    be float32 of that shape first."""
    for t, shape in checks:
        if t.dtype != torch.float32 or tuple(t.shape) != tuple(shape):
            raise ValueError(
                f'{where}: expected float32 of shape {tuple(shape)}, got {t.dtype} '
                f'of shape {tuple(t.shape)}'
            )


def _lib(src: str):
    if src not in _libs:
        _libs[src] = torch.mps.compile_shader(src)
    return _libs[src]


def probe_cg(tp: o3.TensorProduct) -> List[Dict]:
    """Per instruction: the tensor g[a, j, m] of channel 0, read off the module with
    one-hot inputs."""
    ir1, ir2, iro = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
    sl1, sl2, slo = ir1.slices(), ir2.slices(), iro.slices()
    w_off = np.cumsum(
        [0] + [int(np.prod(ins.path_shape)) for ins in tp.instructions]
    )
    tp = copy.deepcopy(tp).to('cpu')
    out = []
    for p, ins in enumerate(tp.instructions):
        if (
            ins.connection_mode != 'uvu'
            or not ins.has_weight
            or ir2[ins.i_in2].mul != 1
        ):
            raise NotImplementedError(f'instruction {ins}')
        if ir1[ins.i_in1].mul != iro[ins.i_out].mul:
            raise NotImplementedError(
                'uvu path with different input and output multiplicity'
            )
        d1 = ir1[ins.i_in1].ir.dim
        d2 = ir2[ins.i_in2].ir.dim
        do = iro[ins.i_out].ir.dim
        B = d1 * d2
        x = torch.zeros(B, ir1.dim, dtype=torch.float32)
        y = torch.zeros(B, ir2.dim, dtype=torch.float32)
        w = torch.zeros(B, tp.weight_numel, dtype=torch.float32)
        for a in range(d1):
            for j in range(d2):
                x[a * d2 + j, sl1[ins.i_in1].start + a] = 1.0
                y[a * d2 + j, sl2[ins.i_in2].start + j] = 1.0
        w[:, int(w_off[p])] = 1.0  # this path only
        with torch.no_grad():
            r = tp(x, y, w)[:, slo[ins.i_out].start : slo[ins.i_out].start + do]
        out.append(
            dict(
                g=r.reshape(d1, d2, do).numpy(),
                xs=sl1[ins.i_in1].start,
                d1=d1,
                ys=sl2[ins.i_in2].start,
                os=slo[ins.i_out].start,
                do=do,
                w=int(w_off[p]),
                mul=ir1[ins.i_in1].mul,
            )
        )
    return out


# ---- uvu convolution: kernel layout -----------------------------------------------
#
# Path groups (the path-group parallelism of LunaTP, arXiv:2610.18393): a thread runs
# one group of paths, so it keeps only that group's accumulators live. The kernels
# with every path in one thread slow down once a convolution has more than about 64
# output values per channel (SevenNet-PM-S about 100, SevenNet-PM-M up to 312),
# presumably from register pressure (not measured directly); groups of at most
# GROUP_BETA output slots per channel made those kernels 2-8x faster, while 7net-0
# (51) runs as fast with one group. The per-edge y/w kernel writes one temporary row
# per group, so it is grouped only from GROUP_LIVE_YW on.

GROUP_LIVE = 64
GROUP_LIVE_YW = 128
GROUP_BETA = 32
SIMD_THREADS = 256  # threads per threadgroup of the kernels that use simd_sum

_simd_width: List[int] = []


def _gpu_simd_width() -> int:
    """SIMD width of this GPU (32 on every Apple GPU so far); the y/w kernels sum
    over channels with simd_sum only when it is 32."""
    if not _simd_width:
        if not torch.backends.mps.is_available():
            return 0  # source only (no kernels run): the per-channel layout
        lib = _lib(
            '#include <metal_stdlib>\nusing namespace metal;\n'
            'kernel void w(device float* o, uint i [[thread_position_in_grid]]) '
            '{ o[i] = 0.0f; }'
        )
        _simd_width.append(int(lib.w.thread_execution_width))
    return _simd_width[0]


def yw_group_size(mul: int) -> tuple:
    """Threadgroup of the y/w kernels with simd_sum: a multiple of 32 channels of one
    edge in x (at most SIMD_THREADS, so any channel count that is a multiple of 32
    stays within the 1,024 threads a threadgroup may have), edges in y."""
    w = min(mul, SIMD_THREADS)
    return (w, max(1, SIMD_THREADS // w), 1)


_SIMD_PROBE = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* lane_o, device float* sum_u, device float* sum_key,
    constant int& mul, constant int& E, uint3 pos [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int u = pos.x, e = pos.y, g = pos.z;
  const int i = (g * E + e) * mul + u;
  lane_o[i] = float(lane);
  sum_u[i] = simd_sum(float(u));
  sum_key[i] = simd_sum(float(e * 7 + g * 1000));
}
"""
_simd_ok: Dict[int, bool] = {}


def _simd_layout_ok(mul: int) -> bool:
    """The y/w kernels sum the y gradient over a SIMD group with simd_sum, assuming a
    SIMD group is 32 consecutive channels of one (edge, group) with the threadgroups
    of yw_group_size. Metal guarantees the width, not this mapping, so it is checked
    once per channel count on this GPU (a few hundred threads); where it does not
    hold, the
    per-channel layout is used instead."""
    if mul not in _simd_ok:
        ok = False
        try:
            lib = _lib(_SIMD_PROBE)
            dev = torch.device('mps')
            for E, G in ((1, 1), (23, 3)):
                n = mul * E * G
                lane_o, su, sk = (
                    torch.full((n,), -1.0, dtype=torch.float32, device=dev)
                    for _ in range(3)
                )
                lib.probe(
                    lane_o,
                    su,
                    sk,
                    mul,
                    E,
                    threads=(mul, E, G),
                    group_size=yw_group_size(mul),
                )
                lane_o, su, sk = (t.cpu().view(G, E, mul) for t in (lane_o, su, sk))
                u = torch.arange(mul, dtype=torch.float32).expand(G, E, mul)
                e = torch.arange(E, dtype=torch.float32)[None, :, None]
                g = torch.arange(G, dtype=torch.float32)[:, None, None]
                ok = (
                    torch.equal(lane_o, u % 32)
                    and torch.equal(su, u // 32 * 32 * 32 + 496)
                    and torch.equal(sk, (32 * (e * 7 + g * 1000)).expand(G, E, mul))
                )
                if not ok:
                    break
        except Exception:
            ok = False
        if not ok:
            import warnings

            warnings.warn(
                'SIMD groups on this GPU are not 32 consecutive channels of one '
                'edge: '
                'the y/w kernels use the per-channel layout (slower, same results)'
            )
        _simd_ok[mul] = ok
    return _simd_ok[mul]


def _spec(tp: o3.TensorProduct, tol: float = 1e-7) -> Dict:
    """Paths with their nonzero terms (x slot, y slot, out slot, coefficient literal)
    and the slot tables of the generator."""
    ir1, iro = tp.irreps_in1, tp.irreps_out
    mul = max(m.mul for m in ir1)
    if max(m.mul for m in iro) > mul:
        raise NotImplementedError(
            'an output irrep has more channels than any input irrep, the threads '
            'would not fill it'
        )
    paths = probe_cg(tp)
    for P in paths:
        P['terms'] = [
            (
                P['xs'] + int(a),
                P['ys'] + int(j),
                P['os'] + int(m),
                f'{float(P["g"][a, j, m]):.9e}f',
            )
            for a, j, m in zip(*np.nonzero(np.abs(P['g']) > tol))
        ]
    # slot -> (irrep dim, multiplicity)
    all_x = {
        s.start + a: (m.ir.dim, m.mul)
        for m, s in zip(ir1, ir1.slices())
        for a in range(m.ir.dim)
    }
    all_o = {
        s.start + a: (m.ir.dim, m.mul)
        for m, s in zip(iro, iro.slices())
        for a in range(m.ir.dim)
    }
    return dict(
        nx=ir1.dim,
        ny=tp.irreps_in2.dim,
        nw=tp.weight_numel,
        nout=iro.dim,
        mul=mul,
        paths=paths,
        all_x=all_x,
        all_o=all_o,
        live=len({t[2] for P in paths for t in P['terms']}),
    )


def path_groups(spec: Dict, beta: int) -> List[List[int]]:
    """Paths packed into groups of at most beta output slots per channel, first by
    input irrep (so a group reads few x slots), then first-fit decreasing."""
    by_x: Dict = {}
    for i, P in enumerate(spec['paths']):
        by_x.setdefault((P['xs'], P['mul']), []).append(i)
    groups = []
    for key in sorted(by_x):
        bins: List = []
        for i in sorted(by_x[key], key=lambda i: -spec['paths'][i]['do']):
            d = spec['paths'][i]['do']
            for b in bins:
                if b[0] + d <= beta:
                    b[0] += d
                    b[1].append(i)
                    break
            else:
                bins.append([d, [i]])
        groups += [b[1] for b in bins]
    return groups


def x_groups(spec: Dict) -> List[List[int]]:
    """Paths grouped by the input irrep they read, so that each group of the x
    adjoint owns the x slots of its irrep."""
    by_x: Dict = {}
    for i, P in enumerate(spec['paths']):
        by_x.setdefault(P['xs'], []).append(i)
    return [by_x[k] for k in sorted(by_x)]


def merge_shared_outputs(spec: Dict, groups: List[List[int]]) -> List[List[int]]:
    """Forward groups own their output slots: a slot is stored by one group only.
    Groups whose paths write a common output slot (two instructions with the same
    output irrep, which SevenNet's convolution builder never makes but an e3nn
    product may) are merged, so that no partial sum is lost."""
    parent = list(range(len(groups)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: Dict[int, int] = {}
    for gi, G in enumerate(groups):
        for i in G:
            P = spec['paths'][i]
            for slot in range(P['os'], P['os'] + P['do']):
                if slot in seen:
                    parent[root(gi)] = root(seen[slot])
                else:
                    seen[slot] = gi
    merged: Dict[int, List[int]] = {}
    for gi, G in enumerate(groups):
        merged.setdefault(root(gi), []).extend(G)
    return [sorted(G) for _, G in sorted(merged.items())]


def kernel_layout(spec: Dict, grouped: Optional[bool] = None) -> Dict:
    """Groups of the forward (gf), x adjoint (gx) and y/w kernels (gy). grouped None
    applies the rule above; True or False forces it (tests)."""
    one = [list(range(len(spec['paths'])))]
    group_f = spec['live'] > GROUP_LIVE if grouped is None else grouped
    group_y = spec['live'] > GROUP_LIVE_YW if grouped is None else grouped
    simd = spec['mul'] % 32 == 0 and _gpu_simd_width() == 32
    return dict(
        gf=merge_shared_outputs(spec, path_groups(spec, GROUP_BETA))
        if group_f
        else one,
        gx=x_groups(spec) if group_f else one,
        gy=path_groups(spec, GROUP_BETA) if group_y else one,
        simd=simd and _simd_layout_ok(spec['mul']),
    )


# ---- uvu convolution: MSL generator -----------------------------------------------


def generate_msl(
    tp: o3.TensorProduct,
    tol: float = 1e-7,
    tangents: Optional[tuple] = None,
    grouped: Optional[bool] = None,
    spec: Optional[Dict] = None,
    layout: Optional[Dict] = None,
    table: bool = False,
) -> str:
    """MSL source of one convolution's kernels, coefficients inline.

    tangents None: uvu_fwd (F), uvu_adj_x (X), uvu_adj_yw (YW) and uvu_sum_y.
    tangents (hx, hy, hw): the backward of the first backward B(o, x, y, w) = (X, YW)
    for the tangents xd, yd, wd of its outputs, each present if flagged, as
    uvu_fwd_t, uvu_adj_x_t, uvu_adj_yw_t (and uvu_sum_y): o-bar = F(xd, y, w) + F(x,
    yd, w) + F(x, y, wd) x-bar = X(o, yd, w) + X(o, y, wd) y-bar = YWy(o, xd, w) +
    YWy(o, x, wd), w-bar = YWw(o, xd, y) + YWw(o, x, yd) Branches with a common
    output are summed inside one kernel that reads the shared inputs once per edge
    (the multi-level reuse of LunaTP, arXiv:2610.18393).

    table True (eval, first order only): the weights are not read from w (E, nw) but
    interpolated from a radial table, upstream SevenNet's cubic Hermite tables
    (sevenn/nn/radial_table.py), in the layout of its fused CUDA kernels (MDIL-SNU/
    SevenNet a270fc1): tab (K - 1, nw, 4), one float4 per weight and knot interval,
    the cubic in t = (r - r_k) / h. Per edge kk[e] is the interval and tt[e] = t. F
    and X take (tab, kk, tt) in place of w; uvu_adj_yw writes no weight gradient but
    contracts it with dw/dt in registers, sum over its weights of dE/dw dw/dt, one
    partial sum per row of the y temporary in rtmp (the caller sums the rows and
    multiplies by 1/h).

    Grid (channel u, node or edge, group g). In the kernels x<k>, y<j>, o<k> are
    values at e3nn indices (channel 0 offset) of the input, the filter and the output
    or its cotangent, dx<k> and dy<j> those of the tangents; b<j> is the gradient of
    y<j>. Slots and paths of an irrep with fewer channels than the largest are
    guarded by if (u < mul). Every group owns its outputs; the gradient of y is
    summed over channels and groups: by simd_sum over 32 channels where possible (a
    warp-shuffle reduction in LunaTP), then over the rows of a temporary (uvu_sum_y),
    one row per edge if there is only one.
"""
    if table and tangents is not None:
        raise ValueError('radial-table kernels have first derivatives only')
    S = spec if spec is not None else _spec(tp, tol)
    L = layout if layout is not None else kernel_layout(S, grouped)
    nx, ny, nw, nout, mul = S['nx'], S['ny'], S['nw'], S['nout'], S['mul']
    paths, all_x, all_o = S['paths'], S['all_x'], S['all_o']
    gf, gx, gy, simd = L['gf'], L['gx'], L['gy'], L['simd']
    tm = tangents is not None
    hx, hy, hw = tangents if tm else (False, False, False)
    sfx = '_t' if tm else ''
    nl = '\n        '

    def guarded(items: Dict, m_of) -> str:
        """Lines grouped by multiplicity, guarded where it is below the largest."""
        lines = []
        for m in sorted({m_of(i) for i in items}, reverse=True):
            body = ' '.join(c for i, c in items.items() if m_of(i) == m)
            lines.append(body if m == mul else f'if (u < {m}) {{ {body} }}')
        return ' '.join(lines)

    def loads(name, ptr, slots, table):
        # values of a channel that does not exist stay 0, so terms need no guards
        decl = ' '.join(f'float {name}{k} = 0.0f;' for k in slots)
        return (
            decl
            + ' '
            + guarded(
                {k: f'{name}{k} = {ptr}[{k} + u * {table[k][0]}];' for k in slots},
                lambda k: table[k][1],
            )
        )

    def used(G, idx):
        return sorted({t[idx] for i in G for t in paths[i]['terms']})

    def guard(P):
        return '' if P['mul'] == mul else f'if (u < {P["mul"]}) '

    def wload(P):
        if table:
            return (
                f'const float4 c = ce[{P["w"]} + u]; '
                'const float wv = rt_cubic(c, t_edge);'
            )
        return f'const float wv = we[{P["w"]} + u];' + (
            f' const float wdv = wde[{P["w"]} + u];' if hw else ''
        )

    def ptrs(xsrc, osrc):
        lines = []
        if xsrc:
            lines.append(f'device const float* xs = x + {xsrc} * {nx};')
            if hx:
                lines.append(f'device const float* xds = xd + {xsrc} * {nx};')
        if osrc:
            lines.append(f'device const float* ob = obar + {osrc} * {nout};')
        lines.append(f'device const float* ye = y + e * {ny};')
        if hy:
            lines.append(f'device const float* yde = yd + e * {ny};')
        if table:
            lines.append(
                f'device const float4* ce = tab + kk[e] * {nw}; '
                'const float t_edge = tt[e];'
            )
        else:
            lines.append(f'device const float* we = w + e * {nw};')
        if hw:
            lines.append(f'device const float* wde = wd + e * {nw};')
        return nl.join(lines)

    def yload(uy):
        return ' '.join(f'const float y{j} = ye[{j}];' for j in uy) + (
            ' ' + ' '.join(f'const float dy{j} = yde[{j}];' for j in uy)
            if hy
            else ''
        )

    def xload(ux):
        return loads('x', 'xs', ux, all_x) + (
            ' ' + loads('dx', 'xds', ux, all_x) if hx else ''
        )

    def sum_terms(T, f):
        return ' + '.join(f(a, j, m, g) for a, j, m, g in T)

    def owners(groups, size_of):
        return {s: gi for gi, G in enumerate(groups) for i in G for s in size_of(i)}

    def switch(cases):
        return '\n'.join(
            f'    case {gi}: {{\n{c}\n      break;\n    }}' for gi, c in cases
        )

    w_arg = (
        'device const float4* tab, device const int* kk, device const float* tt'
        if table
        else 'device const float* w'
    )
    xd_arg = 'device const float* xd, ' if hx else ''
    yd_arg = 'device const float* yd, ' if hy else ''
    wd_arg = 'device const float* wd, ' if hw else ''

    # ---- forward: F, or F(xd, y, w) + F(x, yd, w) + F(x, y, wd)
    owner = owners(gf, lambda i: [paths[i]['os'] + a for a in range(paths[i]['do'])])
    cases = []
    for gi, G in enumerate(gf):
        ux, uy, uo = used(G, 0), used(G, 1), used(G, 2)
        body = []
        for i in G:
            P = paths[i]
            body.append(f'{guard(P)}{{ {wload(P)}')
            for o in sorted({t[2] for t in P['terms']}):
                T = [t for t in P['terms'] if t[2] == o]
                xy = sum_terms(T, lambda a, j, m, g: f'{g} * x{a} * y{j}')
                if not tm:
                    body.append(f'o{o} += wv * ({xy});')
                    continue
                inner = (
                    [sum_terms(T, lambda a, j, m, g: f'{g} * dx{a} * y{j}')]
                    if hx
                    else []
                ) + (
                    [sum_terms(T, lambda a, j, m, g: f'{g} * x{a} * dy{j}')]
                    if hy
                    else []
                )
                parts = ([f'wv * ({" + ".join(inner)})'] if inner else []) + (
                    [f'wdv * ({xy})'] if hw else []
                )
                body.append(f'o{o} += {" + ".join(parts)};')
            body.append('}')
        own = [k for k in all_o if owner.get(k, 0) == gi]
        store = guarded(
            {
                k: f'p[{k} + u * {all_o[k][0]}] = {f"o{k}" if k in uo else "0.0f"};'
                for k in own
            },
            lambda k: all_o[k][1],
        )
        cases.append(
            (
                gi,
                f"""      {' '.join(f'float o{k} = 0.0f;' for k in uo)}
      for (int k = offs[n]; k < offs[n + 1]; ++k) {{
        const int e = perm[k];
        {ptrs('src[e]', None)}
        {yload(uy)}
        {xload(ux)}
        {nl.join(body)}
      }}
      {store}""",
            )
        )
    helpers = (
        'inline float rt_cubic(float4 c, float t) '
        '{ return fma(fma(fma(c.w, t, c.z), t, c.y), t, c.x); }\n'
        'inline float rt_dcubic(float4 c, float t) '
        '{ return fma(fma(3.0f * c.w, t, 2.0f * c.z), t, c.y); }\n'
        if table
        else ''
    )
    src = f"""#include <metal_stdlib>
using namespace metal;
{helpers}kernel void uvu_fwd{sfx}(device float* out, device const float* x, {xd_arg}device const float* y, {yd_arg}
    {w_arg}, {wd_arg}device const int* src, device const int* perm, device const int* offs,
    uint3 pos [[thread_position_in_grid]]) {{
  const int u = pos.x, n = pos.y, g = pos.z;
  device float* p = out + n * {nout};
  switch (g) {{
{switch(cases)}
  }}
}}
"""  # noqa: E501
    # ---- x adjoint: X, or X(o, yd, w) + X(o, y, wd)
    if not tm or hy or hw:
        owner = owners(
            gx, lambda i: [paths[i]['xs'] + a for a in range(paths[i]['d1'])]
        )
        cases = []
        for gi, G in enumerate(gx):
            ux, uy, uo = used(G, 0), used(G, 1), used(G, 2)
            body = []
            for i in G:
                P = paths[i]
                body.append(f'{guard(P)}{{ {wload(P)}')
                for k in sorted({t[0] for t in P['terms']}):
                    T = [t for t in P['terms'] if t[0] == k]
                    yo = sum_terms(T, lambda a, j, m, g: f'{g} * y{j} * o{m}')
                    if not tm:
                        body.append(f'x{k} += wv * ({yo});')
                        continue
                    parts = (
                        [
                            (
                                'wv * ('
                                + sum_terms(
                                    T, lambda a, j, m, g: f'{g} * dy{j} * o{m}'
                                )
                                + ')'
                            )
                        ]
                        if hy
                        else []
                    ) + ([f'wdv * ({yo})'] if hw else [])
                    body.append(f'x{k} += {" + ".join(parts)};')
                body.append('}')
            own = [k for k in all_x if owner.get(k, 0) == gi]
            store = guarded(
                {
                    k: f'p[{k} + u * {all_x[k][0]}] = '
                    + (f'x{k};' if k in ux else '0.0f;')
                    for k in own
                },
                lambda k: all_x[k][1],
            )
            cases.append(
                (
                    gi,
                    f"""      {' '.join(f'float x{k} = 0.0f;' for k in ux)}
      for (int k = offs[n]; k < offs[n + 1]; ++k) {{
        const int e = perm[k];
        {ptrs(None, 'dst[e]')}
        {yload(uy)}
        {loads('o', 'ob', uo, all_o)}
        {nl.join(body)}
      }}
      {store}""",
                )
            )
        src += f"""kernel void uvu_adj_x{sfx}(device float* xbar, device const float* obar, device const float* y, {yd_arg}
    {w_arg}, {wd_arg}device const int* dst, device const int* perm, device const int* offs,
    uint3 pos [[thread_position_in_grid]]) {{
  const int u = pos.x, n = pos.y, g = pos.z;
  device float* p = xbar + n * {nx};
  switch (g) {{
{switch(cases)}
  }}
}}
"""  # noqa: E501
    # ---- y/w per edge and group: YW, or the y and w parts of the fused second order
    parts_u = mul // 32 if simd else mul
    rows = len(gy) * parts_u
    row = f'(e * {len(gy)} + g) * {parts_u} + ' + ('u / 32' if simd else 'u')
    cases, pads = [], []
    for gi, G in enumerate(gy):
        ux, uy, uo = used(G, 0), used(G, 1), used(G, 2)
        body = []
        for i in G:
            P = paths[i]
            body.append(f'{guard(P)}{{ {wload(P)} float acc = 0.0f;')
            for jj in sorted({t[1] for t in P['terms']}):
                T = [t for t in P['terms'] if t[1] == jj]
                v = sum_terms(T, lambda a, j, m, g: f'{g} * x{a} * o{m}')
                if not tm:
                    body.append(
                        f'{{ const float v = {v}; b{jj} += wv * v; '
                        f'acc += v * y{jj}; }}'
                    )
                    continue
                line = f'{{ const float v = {v};'
                if hx:
                    line += (
                        ' const float vd = '
                        + sum_terms(T, lambda a, j, m, g: f'{g} * dx{a} * o{m}')
                        + ';'
                    )
                bt = (['wv * vd'] if hx else []) + (['wdv * v'] if hw else [])
                at = ([f'vd * y{jj}'] if hx else []) + (
                    [f'v * dy{jj}'] if hy else []
                )
                if bt:
                    line += f' b{jj} += {" + ".join(bt)};'
                if at:
                    line += f' acc += {" + ".join(at)};'
                body.append(line + ' }')
            body.append(
                'rac = fma(acc, rt_dcubic(c, t_edge), rac); }'
                if table
                else f'wb[{P["w"]} + u] = acc; }}'
            )
        bv = [f'b{j}' if j in uy else '0.0f' for j in range(ny)]
        if simd:
            store = (
                ' '.join(f'const float s{j} = simd_sum({bv[j]});' for j in range(ny))
                + (' const float sr = simd_sum(rac);' if table else '')
                + ' if (lane == 0) { '
                + ' '.join(f'yb[{j}] = s{j};' for j in range(ny))
                + (' rt[0] = sr;' if table else '')
                + ' }'
            )
        else:
            store = ' '.join(f'yb[{j}] = {bv[j]};' for j in range(ny)) + (
                ' rt[0] = rac;' if table else ''
            )
        inits = ' '.join(f'float b{j} = 0.0f;' for j in uy) + (
            ' float rac = 0.0f;' if table else ''
        )
        cases.append(
            (
                gi,
                f"""      {inits}
      {yload(uy)}
      {xload(ux)}
      {loads('o', 'ob', uo, all_o)}
      {nl.join(body)}
      {store}""",
            )
        )
        pads.append(
            (
                gi,
                '      '
                + (
                    ''
                    if table
                    else ' '.join(
                        f'{guard(paths[i])}wb[{paths[i]["w"]} + u] = 0.0f;'
                        for i in G
                    )
                ),
            )
        )
    lane = ', uint lane [[thread_index_in_simdgroup]]' if simd else ''
    zero = ('if (lane == 0) ' if simd else '') + (
        f'{{ for (int j = 0; j < {ny}; ++j) yb[j] = 0.0f; rt[0] = 0.0f; }}'
        if table
        else f'for (int j = 0; j < {ny}; ++j) yb[j] = 0.0f;'
    )
    wb_line = (
        f'device float* rt = rtmp + ({row});'
        if table
        else f'device float* wb = wbar + e * {nw};'
    )
    src += f"""kernel void uvu_adj_yw{sfx}(device float* ytmp, device float* {'rtmp' if table else 'wbar'}, device const float* obar,
    device const float* x, {xd_arg}device const float* y, {yd_arg}{w_arg}, {wd_arg}
    device const int* src, device const int* dst, constant int& nreal, uint3 pos [[thread_position_in_grid]]{lane}) {{
  const int u = pos.x, e = pos.y, g = pos.z;
  {wb_line}
  device float* yb = ytmp + ({row}) * {ny};
  if (e >= nreal) {{   // pad edge
    switch (g) {{
{switch(pads)}
    }}
    {zero}
    return;
  }}
  {ptrs('src[e]', 'dst[e]').replace(nl, chr(10) + '  ')}
  switch (g) {{
{switch(cases)}
  }}
}}
kernel void uvu_sum_y(device float* ybar, device const float* ytmp, uint2 pos [[thread_position_in_grid]]) {{
  const int j = pos.x, e = pos.y;
  float acc = 0.0f;
  device const float* t = ytmp + e * {rows} * {ny} + j;
  for (int r = 0; r < {rows}; ++r) acc += t[r * {ny}];
  ybar[e * {ny} + j] = acc;
}}
"""  # noqa: E501
    return src


def _first_order_only():
    if torch.is_grad_enabled():  # create_graph=True
        raise RuntimeError(
            'fused Metal kernels of linear and gate layers have first derivatives '
            'only in eval mode. Second derivatives need train mode '
            '(model.train()), whose PyTorch path for those layers has derivatives '
            'to any order; in eval mode the force head keeps no graph to '
            'differentiate, on any device.'
        )


class FusedTP:
    """Kernels of one tensor product. Holds only sources, sizes and the layout (no
    Metal objects), so it survives deepcopy. grouped None applies the grouping rule;
    True or False forces it (tests)."""

    def __init__(self, tp: o3.TensorProduct, grouped: Optional[bool] = None):
        spec = _spec(tp)
        L = kernel_layout(spec, grouped)
        self.mul, self.nx, self.ny, self.nw, self.nout = (
            spec['mul'],
            spec['nx'],
            spec['ny'],
            spec['nw'],
            spec['nout'],
        )
        self.live = spec['live']
        self.ngf, self.ngx, self.ngy = len(L['gf']), len(L['gx']), len(L['gy'])
        self.simd = L['simd']
        # rows of the y temporary per edge
        self.yrows = self.ngy * (self.mul // 32 if self.simd else self.mul)
        self.src = generate_msl(tp, spec=spec, layout=L)
        _lib(self.src)
        # fused second-order kernels per set of tangents, compiled on first use
        self.src_t = {
            (hx, hy, hw): generate_msl(
                tp, tangents=(hx, hy, hw), spec=spec, layout=L
            )
            for hx in (False, True)
            for hy in (False, True)
            for hw in (False, True)
            if hx or hy or hw
        }
        # radial-table kernels (eval, first order), compiled on first use
        self.src_tab = generate_msl(tp, spec=spec, layout=L, table=True)


# the number of real edges of a padded edge list, kept on that tensor (see
# mark_pad_edges): it travels with the graph, so no other call can see it
_PAD_ATTR = '_mps_real_edges'


def mark_pad_edges(edge_idx: torch.Tensor, num_real: int) -> None:
    """Note on edge_idx that its edges from num_real on are pad edges (all zero). An
    in-place change of edge_idx (a new version) drops the note."""
    setattr(edge_idx, _PAD_ATTR, (int(num_real), edge_idx._version))


def real_edges(edge_idx: torch.Tensor) -> Optional[int]:
    """The num_real given to mark_pad_edges, or None (no note, or edge_idx changed in
    place since)."""
    note = getattr(edge_idx, _PAD_ATTR, None)
    if note is None or note[1] != edge_idx._version:
        return None
    return note[0]


class EdgeCsr:
    """CSR views of one edge list: edges per destination and per source, without pad
    edges at the end. edge_idx[0] is the destination of a message and edge_idx[1] its
    source, as in IrrepsConvolution. Built once and never changed (attributes cannot
    be set): a forward and its backward keep the graph they started with, whatever
    other calls on the same model do."""

    def __init__(self, edge_idx: torch.Tensor, num_nodes: int):
        # Built where the edges are (the GPU in use): a stable sort orders the edges
        # by destination and by source, and a binary search gives the offsets. Only
        # three numbers for the checks below go to the CPU, so the edge list is not
        # copied there and sorted at every new graph (in MD: every step).
        idx = edge_idx.detach()
        device = idx.device
        num_edges = int(idx.shape[1])
        expected = real_edges(edge_idx)
        # the tail must be the announced pad edges (all zero), or nothing is cut off
        pad = expected is not None and 0 <= expected <= num_edges
        tail = 0
        if num_edges:
            parts = [idx.min(), idx.max()]
            if pad:
                parts.append(idx[:, expected:].any().to(idx.dtype))
            checks = torch.stack(parts).cpu().tolist()
            if checks[0] < 0 or checks[1] >= num_nodes:
                raise ValueError(f'edge index out of range for {num_nodes} atoms')
            tail = checks[2] if pad else 0
        num_real = expected if pad and not tail else num_edges
        bounds = torch.arange(num_nodes + 1, device=device, dtype=idx.dtype)

        def csr(key):
            ordered, perm = torch.sort(key[:num_real], stable=True)
            offs = torch.searchsorted(ordered, bounds)  # edges with key < node
            return perm.to(torch.int32), offs.to(torch.int32)

        dperm, doffs = csr(idx[0])
        sperm, soffs = csr(idx[1])
        self.__dict__.update(
            # own copies: an int32 edge list edited in place later must not change
            # a plan already given out
            src=idx[1].to(torch.int32, copy=True),
            dst=idx[0].to(torch.int32, copy=True),
            dperm=dperm,
            doffs=doffs,
            sperm=sperm,
            soffs=soffs,
            num_edges=num_edges,
            num_real=int(num_real),
            num_nodes=int(num_nodes),
            # per-graph cache, not passed to the kernels: the radial-table knot
            # coordinates (modules._table_conv) and the chunk plans
            # (chunked._chunk_plans) of this graph
            cache={},
        )

    def kernel_args(self) -> Dict:
        """The CSR arrays and counts, as the launch functions take them."""
        return {k: v for k, v in self.__dict__.items() if k != 'cache'}

    def __setattr__(self, name, value):
        raise AttributeError('an EdgeCsr is read-only: build a new one')

    def __delattr__(self, name):
        raise AttributeError('an EdgeCsr is read-only')


class EdgePlan:
    """The last EdgeCsr of a prepared model (one per model, shared by its
    convolutions, so that they sort the edges once per graph). get() returns the
    cached EdgeCsr for the same tensor (object identity), version, node count and
    pad note, else a new one. A returned EdgeCsr is never changed, so two calls on
    one model (threads, or a call made from inside another) cannot swap graphs: each
    keeps the one it got.

    Writes that PyTorch does not count as a new version (through .data, the storage,
    or a DLPack alias) are not seen; checking the contents would cost a GPU-to-CPU
    sync per convolution. An edge tensor on the Apple GPU cannot share memory with a
    NumPy array (.to('mps') copies)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._csr: Optional[EdgeCsr] = None
        self._key = None  # (edge_idx, its version, node count, real edges)

    def get(self, edge_idx: torch.Tensor, num_nodes: int) -> EdgeCsr:
        key = (edge_idx, edge_idx._version, int(num_nodes), real_edges(edge_idx))
        with self._lock:
            csr, old = self._csr, self._key
        if (
            csr is not None
            and old[0] is key[0]
            and old[1:] == key[1:]
        ):
            return csr
        csr = EdgeCsr(edge_idx, num_nodes)
        with self._lock:
            self._csr, self._key = csr, key
        return csr

    def drop_caches(self, edge_idx: Optional[torch.Tensor] = None) -> None:
        """Empty the cache of the last EdgeCsr (knot coordinates, chunk plans: up to
        8 bytes per edge) at the end of a call on edge_idx, only if that EdgeCsr is
        edge_idx's: another call's graph keeps its cache. None: whatever the last
        graph is. A call whose EdgeCsr was replaced by another graph's (a call made
        inside it) gets a new one, and computes its caches again."""
        with self._lock:
            csr, key = self._csr, self._key
        if csr is not None and (edge_idx is None or key[0] is edge_idx):
            csr.cache.clear()

    @property
    def last(self) -> Optional[EdgeCsr]:
        """The EdgeCsr of the last graph (for inspection)."""
        return self._csr

    def __getstate__(self):
        # deepcopy / pickle: an empty cache (it is rebuilt at the next call; the
        # knot coordinates hold a weak reference, which cannot be pickled)
        return {}

    def __setstate__(self, state):
        # also for a plan pickled by an older version, whatever its attributes
        self.__init__()


# ---- uvu convolution: launches ----------------------------------------------------


def _yw(lib, name: str, ybar, args, K: FusedTP, p: Dict) -> None:
    """Per-edge y/w kernel `name` (args after its ytmp argument), then the sum of the
    rows of ytmp into ybar, unless there is one row per edge."""
    E, ny = p['num_edges'], ybar.shape[1]
    ytmp = ybar if K.yrows == 1 else ybar.new_empty((E * K.yrows, ny))
    # a SIMD group is 32 channels of one edge (checked by _simd_layout_ok)
    kw = dict(group_size=yw_group_size(K.mul)) if K.simd else {}
    getattr(lib, name)(ytmp, *args, threads=(K.mul, E, K.ngy), **kw)
    if K.yrows > 1:
        lib.uvu_sum_y(ybar, ytmp, threads=(ny, E))


def _uvu_fwd(x, y, w, K: FusedTP, p: Dict):
    out = x.new_empty((p['num_nodes'], K.nout))
    if p['num_nodes'] > 0:
        _lib(K.src).uvu_fwd(
            out,
            x.contiguous(),
            y.contiguous(),
            w.contiguous(),
            p['src'],
            p['dperm'],
            p['doffs'],
            threads=(K.mul, p['num_nodes'], K.ngf),
        )
    return out


def _uvu_adj_x(obar, y, w, K: FusedTP, p: Dict):
    xbar = obar.new_empty((p['num_nodes'], K.nx))
    if p['num_nodes'] > 0:
        _lib(K.src).uvu_adj_x(
            xbar,
            obar.contiguous(),
            y.contiguous(),
            w.contiguous(),
            p['dst'],
            p['sperm'],
            p['soffs'],
            threads=(K.mul, p['num_nodes'], K.ngx),
        )
    return xbar


def _uvu_adj_yw(obar, x, y, w, K: FusedTP, p: Dict):
    ybar, wbar = y.new_empty(y.shape), w.new_empty(w.shape)
    if p['num_edges'] > 0:
        _yw(
            _lib(K.src),
            'uvu_adj_yw',
            ybar,
            (
                wbar,
                obar.contiguous(),
                x.contiguous(),
                y.contiguous(),
                w.contiguous(),
                p['src'],
                p['dst'],
                p['num_real'],
            ),
            K,
            p,
        )
    return ybar, wbar


def _uvu_second(obar, x, y, w, xd, yd, wd, K: FusedTP, p: Dict, need):
    """Backward of B(o, x, y, w) = (X(o, y, w), YW(o, x, y, w)) for the tangents xd,
    yd, wd of its outputs (None if absent): the gradients to (o, x, y, w), each None
    where not needed or zero. Three fused kernels (generate_msl with tangents)."""
    hx, hy, hw = xd is not None, yd is not None, wd is not None
    _check_inputs(
        'uvu kernel, second order',
        *[(t, s.shape) for t, s in ((xd, x), (yd, y), (wd, w)) if t is not None],
    )
    lib = _lib(K.src_t[(hx, hy, hw)])
    obar, x, y, w = obar.contiguous(), x.contiguous(), y.contiguous(), w.contiguous()
    tang = [t.contiguous() if t is not None else None for t in (xd, yd, wd)]
    t_x = [tang[0]] if hx else []
    t_y = [tang[1]] if hy else []
    t_w = [tang[2]] if hw else []
    N, E = p['num_nodes'], p['num_edges']
    g_o = g_x = g_y = g_w = None
    if need[0]:
        g_o = x.new_empty((N, K.nout))
        if N > 0:
            lib.uvu_fwd_t(
                g_o,
                x,
                *t_x,
                y,
                *t_y,
                w,
                *t_w,
                p['src'],
                p['dperm'],
                p['doffs'],
                threads=(K.mul, N, K.ngf),
            )
    if need[1] and (hy or hw):
        g_x = x.new_empty((N, K.nx))
        if N > 0:
            lib.uvu_adj_x_t(
                g_x,
                obar,
                y,
                *t_y,
                w,
                *t_w,
                p['dst'],
                p['sperm'],
                p['soffs'],
                threads=(K.mul, N, K.ngx),
            )
    want_y, want_w = need[2] and (hx or hw), need[3] and (hx or hy)
    if want_y or want_w:
        g_y, g_w = y.new_empty(y.shape), w.new_empty(w.shape)
        if E > 0:
            _yw(
                lib,
                'uvu_adj_yw_t',
                g_y,
                (
                    g_w,
                    obar,
                    x,
                    *t_x,
                    y,
                    *t_y,
                    w,
                    *t_w,
                    p['src'],
                    p['dst'],
                    p['num_real'],
                ),
                K,
                p,
            )
        g_y, g_w = (g_y if want_y else None), (g_w if want_w else None)
    return g_o, g_x, g_y, g_w


def _acc(a, b):
    return b if a is None else a if b is None else a + b


class _UvuFwd(torch.autograd.Function):
    """F(x, y, w) -> o with the edge plan as a dict, so that later derivatives do not
    depend on a plan rebuilt since."""

    @staticmethod
    def forward(ctx, x, y, w, K: FusedTP, p: Dict):
        ctx.save_for_backward(x, y, w)
        ctx.K, ctx.p = K, p
        return _uvu_fwd(x, y, w, K, p)

    @staticmethod
    def backward(ctx, obar):
        x, y, w = ctx.saved_tensors
        K, p = ctx.K, ctx.p
        n = ctx.needs_input_grad
        if n[1] or n[2]:
            xbar, ybar, wbar = _UvuB.apply(obar, x, y, w, K, p, n[0])
            return xbar, ybar, wbar, None, None
        xbar = _UvuAdjX.apply(obar, y, w, K, p) if n[0] else None
        return xbar, None, None, None, None


class _UvuB(torch.autograd.Function):
    """The first backward as one node, B(o, x, y, w) -> (xbar, ybar, wbar) with
    xbar = X(o, y, w) and (ybar, wbar) = YW(o, x, y, w), so that its backward gets
    the tangents of all three outputs at once and runs the fused kernels
    (_uvu_second).
    Under create_graph it is the composition of the differentiable kernels instead,
    so derivatives exist to any order."""

    @staticmethod
    def forward(ctx, obar, x, y, w, K: FusedTP, p: Dict, need_x: bool):
        ctx.save_for_backward(obar, x, y, w)
        ctx.K, ctx.p = K, p
        ctx.set_materialize_grads(False)
        xbar = _uvu_adj_x(obar, y, w, K, p) if need_x else None
        ybar, wbar = _uvu_adj_yw(obar, x, y, w, K, p)
        return xbar, ybar, wbar

    @staticmethod
    def backward(ctx, xd, yd, wd):
        obar, x, y, w = ctx.saved_tensors
        K, p = ctx.K, ctx.p
        need = ctx.needs_input_grad[:4]
        if xd is None and yd is None and wd is None:
            return (None,) * 7
        if not torch.is_grad_enabled():
            return (*_uvu_second(obar, x, y, w, xd, yd, wd, K, p, need),) + (
                None,
            ) * 3
        g = [None] * 4
        if xd is not None:
            g = [
                _acc(a, b)
                for a, b in zip(g, _UvuAdjX.grads(obar, y, w, xd, K, p, need))
            ]
        if yd is not None or wd is not None:
            g = [
                _acc(a, b)
                for a, b in zip(
                    g, _UvuAdjYW.grads(obar, x, y, w, yd, wd, K, p, need)
                )
            ]
        return (*g,) + (None,) * 3


class _UvuAdjX(torch.autograd.Function):
    """X(o, y, w) -> xbar. Its derivative to o is F(xd, y, w), to y and w the YW
    kernel with x = xd."""

    @staticmethod
    def forward(ctx, obar, y, w, K: FusedTP, p: Dict):
        ctx.save_for_backward(obar, y, w)
        ctx.K, ctx.p = K, p
        return _uvu_adj_x(obar, y, w, K, p)

    @staticmethod
    def backward(ctx, xd):
        obar, y, w = ctx.saved_tensors
        n = ctx.needs_input_grad
        g_o, _, g_y, g_w = _UvuAdjX.grads(
            obar, y, w, xd, ctx.K, ctx.p, (n[0], False, n[1], n[2])
        )
        return g_o, g_y, g_w, None, None

    @staticmethod
    def grads(obar, y, w, xd, K, p, need):
        """Gradients to (o, x, y, w) of <xd, X(o, y, w)>, which has no x."""
        g_o = _UvuFwd.apply(xd, y, w, K, p) if need[0] else None
        g_y = g_w = None
        if need[2] or need[3]:
            g_y, g_w = _UvuAdjYW.apply(obar, xd, y, w, K, p)
        return g_o, None, g_y, g_w


class _UvuAdjYW(torch.autograd.Function):
    """YW(o, x, y, w) -> (ybar, wbar), where ybar does not depend on y nor wbar on w.

    With cotangents yd, wd: <yd, ybar> + <wd, wbar> = <o, F(x, yd, w) + F(x, y, wd)>,
    as a function of o and of x; its derivative to y is the ybar part of YW(o, x, y,
    wd), to w the wbar part of YW(o, x, yd, w)."""

    @staticmethod
    def forward(ctx, obar, x, y, w, K: FusedTP, p: Dict):
        ctx.save_for_backward(obar, x, y, w)
        ctx.K, ctx.p = K, p
        return _uvu_adj_yw(obar, x, y, w, K, p)

    @staticmethod
    def backward(ctx, yd, wd):
        obar, x, y, w = ctx.saved_tensors
        g = _UvuAdjYW.grads(
            obar, x, y, w, yd, wd, ctx.K, ctx.p, ctx.needs_input_grad[:4]
        )
        return (*g, None, None)

    @staticmethod
    def grads(obar, x, y, w, yd, wd, K, p, need):
        """Gradients to (o, x, y, w) of <yd, ybar> + <wd, wbar>; yd or wd may be
        None."""
        g_o = g_x = g_y = g_w = None
        if need[0]:
            g_o = _acc(
                _UvuFwd.apply(x, yd, w, K, p) if yd is not None else None,
                _UvuFwd.apply(x, y, wd, K, p) if wd is not None else None,
            )
        if need[1]:
            g_x = _acc(
                _UvuAdjX.apply(obar, yd, w, K, p) if yd is not None else None,
                _UvuAdjX.apply(obar, y, wd, K, p) if wd is not None else None,
            )
        if need[2] and wd is not None:
            g_y = _UvuAdjYW.apply(obar, x, y, wd, K, p)[0]
        if need[3] and yd is not None:
            g_w = _UvuAdjYW.apply(obar, x, yd, w, K, p)[1]
        return g_o, g_x, g_y, g_w


class FusedUvu(_UvuFwd):
    """x (N, nx), y (E, ny), w (E, nw) -> (N, nout), with hand-written derivatives to
    any order."""

    @staticmethod
    def forward(ctx, x, y, w, K: FusedTP, plan: EdgeCsr):
        # the kernels index with 32-bit integers
        _check_int32(
            'convolution kernel',
            plan.num_edges * max(K.yrows * K.ny, K.nw),
            plan.num_nodes * max(K.nx, K.nout),
        )
        _check_inputs(
            'uvu kernel',
            (x, (plan.num_nodes, K.nx)),
            (y, (plan.num_edges, K.ny)),
            (w, (plan.num_edges, K.nw)),
        )
        # the EdgeCsr is never changed, so the backward sees this graph. The inputs
        # are saved as given: a contiguous copy made here would not be connected to
        # the caller's graph, and higher derivatives through it would be lost; the
        # launches make their own contiguous copies.
        return _UvuFwd.forward(ctx, x, y, w, K, plan.kernel_args())


# ---- uvu convolution with the weights read from a radial table (eval) -------------


def _tab_fwd(x, y, tab, kk, tt, K: FusedTP, p: Dict):
    out = x.new_empty((p['num_nodes'], K.nout))
    if p['num_nodes'] > 0:
        _lib(K.src_tab).uvu_fwd(
            out, x.contiguous(), y.contiguous(), tab, kk, tt,
            p['src'], p['dperm'], p['doffs'], threads=(K.mul, p['num_nodes'], K.ngf),
        )
    return out


def _tab_adj_x(obar, y, tab, kk, tt, K: FusedTP, p: Dict):
    xbar = obar.new_empty((p['num_nodes'], K.nx))
    if p['num_nodes'] > 0:
        _lib(K.src_tab).uvu_adj_x(
            xbar, obar.contiguous(), y.contiguous(), tab, kk, tt,
            p['dst'], p['sperm'], p['soffs'], threads=(K.mul, p['num_nodes'], K.ngx),
        )
    return xbar


# temporaries of one launch of the radial-table y/w kernel
TABLE_YW_BYTES = 256 * 2**20
TABLE_YW_MIN_EDGES = 8192


def table_yw_chunk(K: FusedTP) -> int:
    """Edges per launch of the radial-table y/w kernel: its temporaries (yrows x (ny
    + 1) floats per edge) stay within TABLE_YW_BYTES, as the chunked radial
    weights (sevenn/mps/chunked.py) bound theirs; at least TABLE_YW_MIN_EDGES."""
    per_edge = 4 * K.yrows * (K.ny + 1)
    return max(TABLE_YW_MIN_EDGES, TABLE_YW_BYTES // per_edge)


def _tab_adj_yr(obar, x, y, tab, kk, tt, inv_h: float, K: FusedTP, p: Dict):
    """(ybar, rbar): the y gradient, and dE/dr = 1/h sum_w dE/dw dw/dt per edge. The
    kernel runs over chunks of edges (table_yw_chunk), so that its temporaries do not
    grow with the graph."""
    E, nreal = p['num_edges'], p['num_real']
    ybar, rbar = y.new_empty(y.shape), y.new_empty((E,))
    if E == 0:
        return ybar, rbar
    lib = _lib(K.src_tab)
    obar, x, y = obar.contiguous(), x.contiguous(), y.contiguous()
    kw = dict(group_size=yw_group_size(K.mul)) if K.simd else {}
    chunk = table_yw_chunk(K)
    for a in range(0, E, chunk):
        b = min(E, a + chunk)
        n = b - a
        yb = ybar[a:b] if a == 0 and b == E else y.new_empty((n, K.ny))
        ytmp = yb if K.yrows == 1 else y.new_empty((n * K.yrows, K.ny))
        rtmp = y.new_empty((n * K.yrows,))
        # per-edge inputs of the chunk as their own buffers (index 0 = edge a)
        lib.uvu_adj_yw(
            ytmp, rtmp, obar, x, y[a:b].contiguous(), tab,
            kk[a:b].contiguous(), tt[a:b].contiguous(),
            p['src'][a:b].contiguous(), p['dst'][a:b].contiguous(),
            max(0, min(n, nreal - a)),
            threads=(K.mul, n, K.ngy), **kw,
        )
        if K.yrows > 1:
            lib.uvu_sum_y(yb, ytmp, threads=(K.ny, n))
        if yb.data_ptr() != ybar.data_ptr():
            ybar[a:b] = yb
        torch.mul(rtmp.view(n, K.yrows).sum(1), inv_h, out=rbar[a:b])
    return ybar, rbar


class TableUvu(torch.autograd.Function):
    """x (N, nx), y (E, ny), r (E,) -> (N, nout) with the weights of edge e
    interpolated in the kernels from tab (K - 1, nw, 4) at knot interval kk[e] and
    t = tt[e], with knot spacing 1/inv_h. Eval only: first derivatives to x, y and
    r; no gradient to the table. kk, tt: see table_coords."""

    @staticmethod
    def forward(ctx, x, y, r, tab, kk, tt, inv_h: float, K: FusedTP, plan: EdgeCsr):
        # 32-bit indices: per-edge inputs, node features, the table, and the y/w
        # temporaries of one chunk of edges
        _check_int32(
            'convolution kernel (radial table)',
            plan.num_edges * K.ny,
            plan.num_nodes * max(K.nx, K.nout),
            tab.numel(),
            min(plan.num_edges, table_yw_chunk(K)) * K.yrows * K.ny,
        )
        _check_inputs(
            'uvu kernel (radial table)',
            (x, (plan.num_nodes, K.nx)),
            (y, (plan.num_edges, K.ny)),
            (tab, (tab.shape[0], K.nw, 4)),
            (tt, (plan.num_edges,)),
        )
        if (
            kk.dtype != torch.int32
            or tuple(kk.shape) != (plan.num_edges,)
            or not kk.is_contiguous()
        ):
            raise ValueError(
                'uvu kernel (radial table): expected contiguous int32 knot '
                f'intervals of shape '
                f'{(plan.num_edges,)}, got {kk.dtype} of shape {tuple(kk.shape)}'
            )
        if tab.shape[0] < 1 or not (tab.is_contiguous() and tt.is_contiguous()):
            raise ValueError(
                'uvu kernel (radial table): expected a non-empty contiguous table '
                'and contiguous t'
            )
        # kk values are trusted (no GPU sync per call): table_coords keeps them in
        # range
        p = plan.kernel_args()
        ctx.save_for_backward(x, y, tab, kk, tt)
        ctx.K, ctx.p, ctx.inv_h = K, p, inv_h
        return _tab_fwd(x, y, tab, kk, tt, K, p)

    @staticmethod
    def backward(ctx, obar):
        if torch.is_grad_enabled():
            raise RuntimeError(
                'radial-table convolution kernels have first derivatives only '
                '(create_graph). Second derivatives need the exact radial networks '
                '(SevenNetCalculator(..., radial_table=False) or '
                'SEVENN_MPS_RADIAL_TABLE=off) and train mode (model.train())'
            )
        x, y, tab, kk, tt = ctx.saved_tensors
        K, p = ctx.K, ctx.p
        n = ctx.needs_input_grad
        xbar = _tab_adj_x(obar, y, tab, kk, tt, K, p) if n[0] else None
        ybar = rbar = None
        if n[1] or n[2]:
            ybar, rbar = _tab_adj_yr(obar, x, y, tab, kk, tt, ctx.inv_h, K, p)
        return xbar, ybar, rbar, None, None, None, None, None, None


def table_coords(r: torch.Tensor, r0: float, inv_h: float, intervals: int):
    """Knot interval (int32) and t per edge for a uniform table, as upstream's
    RadialTable: u = (r - r0) / h, k = floor(u) clamped to [0, intervals - 1], t = u
    - k (r below r0 extrapolates the first cubic). Float32 on the GPU."""
    r = r.detach()
    u = (r - r0) * inv_h
    # NaN or infinite r: an interval in range (the kernels read the table without
    # bounds checks); t stays NaN or infinite, so the result does too
    if intervals < 1:
        raise ValueError('a radial table needs at least one knot interval')
    k = u.floor().nan_to_num_(0.0).clamp_(0, intervals - 1)
    # again in integer space: above 2**24 intervals float32 rounds intervals - 1 up
    kk = k.to(torch.int32).clamp_(0, intervals - 1).contiguous()
    return kk, (u - k).contiguous()


# ---- node level: a linear map with a block-sparse matrix, optionally one matrix per
# atom type --------------

_CSR_SHADER = """#include <metal_stdlib>
using namespace metal;
// out[n, o] = b[o] + sum_k val[k] * x[n, idx[k]], k in ptr[t * no + o] .. ptr[t * no + o + 1], t = type of node n
kernel void csr_mm(device float* out, device const float* x, device const int* ptr, device const int* idx,
    device const float* val, device const float* b, device const int* types, constant int* d,
    uint2 pos [[thread_position_in_grid]]) {
  const int o = pos.x, n = pos.y, ni = d[0], no = d[1], typed = d[2];
  const int r = (typed ? types[n] : 0) * no + o;
  device const float* xn = x + n * ni;
  float acc = b[o];
  for (int k = ptr[r]; k < ptr[r + 1]; ++k) acc += val[k] * xn[idx[k]];
  out[n * no + o] = acc;
}
"""  # noqa: E501


def _to_csr(rows, cols, vals, nrow, device):
    order = np.lexsort((cols, rows))
    ptr = np.bincount(rows + 1, minlength=nrow + 1)
    return (
        torch.tensor(np.cumsum(ptr), dtype=torch.int32, device=device),
        torch.tensor(cols[order], dtype=torch.int32, device=device),
        torch.tensor(vals[order], dtype=torch.float32, device=device),
    ), order.astype(np.int32)


class CsrMap:
    """x (N, ni) -> (N, no) by matrices S[t] (ni, no) given as numpy triplets per
    type, plus a constant bias."""

    def __init__(
        self,
        triplets: List,
        bias: np.ndarray,
        ni: int,
        no: int,
        device,
        keep_order: bool = False,
    ):
        nt = len(triplets)
        rows = np.concatenate(
            [t[1] + i * no for i, t in enumerate(triplets)]
        )  # (type, out)
        cols = np.concatenate([t[0] for t in triplets])
        vals = np.concatenate([t[2] for t in triplets])
        self.fwd, order_fwd = _to_csr(rows, cols, vals, nt * no, device)
        rows = np.concatenate(
            [t[0] + i * ni for i, t in enumerate(triplets)]
        )  # (type, in)
        cols = np.concatenate([t[1] for t in triplets])
        self.adj, order_adj = _to_csr(rows, cols, vals, nt * ni, device)
        # with the same positions, new values need no new sort (set_values)
        self.order = (order_fwd, order_adj) if keep_order else None
        self.bias = torch.tensor(bias, dtype=torch.float32, device=device)
        self.zero = torch.zeros(ni, dtype=torch.float32, device=device)
        self.dfwd = torch.tensor(
            [ni, no, int(nt > 1)], dtype=torch.int32, device=device
        )
        self.dadj = torch.tensor(
            [no, ni, int(nt > 1)], dtype=torch.int32, device=device
        )
        self.notype = torch.zeros(1, dtype=torch.int32, device=device)
        self.ni, self.no, self.nt = ni, no, nt

    def set_values(self, vals: np.ndarray, bias: np.ndarray) -> None:
        """New values for the same triplet positions, in the order given at
        construction."""
        for (_, _, v), order in zip((self.fwd, self.adj), self.order):
            v.copy_(torch.from_numpy(np.ascontiguousarray(vals[order])))
        self.bias.copy_(torch.from_numpy(np.asarray(bias, dtype=np.float32)))
        self.__dict__.pop('_dense', None)

    def dense(self):
        """For a map without types: the rows of its (ni, no) matrix that are not
        zero (the inputs the layer reads) as (start, stop, rows or None, matrix): a
        layer reading only part of its input (e.g. its scalars) multiplies only those
        columns of x. Built once from the CSR rows; for many atoms one dense product
        is faster than the sparse kernel."""
        if self.__dict__.get('_dense') is None:
            ptr, idx, val = self.fwd
            out = torch.repeat_interleave(
                torch.arange(self.no, device=ptr.device), (ptr[1:] - ptr[:-1]).long()
            )
            W = torch.zeros(
                (self.ni, self.no), dtype=val.dtype, device=val.device
            ).index_put_((idx.long(), out), val, accumulate=True)
            rows = torch.unique(idx.long())
            a, b = (int(rows[0]), int(rows[-1]) + 1) if rows.numel() else (0, 0)
            if rows.numel() == self.ni:
                self._dense = (0, self.ni, None, W)
            else:
                part = None if b - a == rows.numel() else rows
                self._dense = (a, b, part, W.index_select(0, rows).contiguous())
        return self._dense


class CsrApply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, M: CsrMap, types: Optional[torch.Tensor]):
        _check_int32('linear kernel', x.shape[0] * max(M.ni, M.no))
        _check_inputs('linear kernel', (x, (x.shape[0], M.ni)))
        if M.nt > 1 and (
            types is None
            or types.shape != (x.shape[0],)
            or types.dtype != torch.int32
            or types.device != x.device
            or not types.is_contiguous()
        ):
            # the kernel reads 32-bit indices from a raw buffer
            raise ValueError(
                f'linear kernel: expected one int32 atom type for each of '
                f'{x.shape[0]} atoms, on {x.device}'
            )
        ctx.M, ctx.types = M, types if types is not None else M.notype
        x = x.contiguous()
        out = x.new_empty((x.shape[0], M.no))
        if x.shape[0] > 0:  # no launch on an empty grid
            _lib(_CSR_SHADER).csr_mm(
                out, x, *M.fwd, M.bias, ctx.types, M.dfwd, threads=(M.no, x.shape[0])
            )
        return out

    @staticmethod
    def backward(ctx, obar):
        _first_order_only()
        M = ctx.M
        obar = obar.contiguous()
        xbar = obar.new_empty((obar.shape[0], M.ni))
        if obar.shape[0] > 0:
            _lib(_CSR_SHADER).csr_mm(
                xbar,
                obar,
                *M.adj,
                M.zero,
                ctx.types,
                M.dadj,
                threads=(M.ni, obar.shape[0]),
            )
        return xbar, None, None


# ---- gate activation: slot tables, one kernel forward and one backward
# ------------------------------------

_GATE_SHADER = """#include <metal_stdlib>
using namespace metal;
inline float act(int c, float x) {
  return c == 0 ? x / (1.0f + exp(-x)) : tanh(x);
}
inline float dact(int c, float x) {
  if (c == 0) { const float s = 1.0f / (1.0f + exp(-x)); return s + x * s * (1.0f - s); }
  const float t = tanh(x);
  return 1.0f - t * t;
}
// out[o] = cst[o] * act(x[src[o]]) * (gated[o] >= 0 ? x[gated[o]] : 1), cst includes the normalisation of e3nn
kernel void gate_fwd(device float* out, device const float* x, device const int* src, device const int* gated,
    device const int* code, device const float* cst, constant int* d, uint2 pos [[thread_position_in_grid]]) {
  const int o = pos.x, n = pos.y;
  device const float* xn = x + n * d[0];
  float v = cst[o] * act(code[o], xn[src[o]]);
  if (gated[o] >= 0) v *= xn[gated[o]];
  out[n * d[1] + o] = v;
}
kernel void gate_adj(device float* xbar, device const float* obar, device const float* x, device const int* src,
    device const int* gated, device const int* code, device const float* cst, device const int* iptr,
    device const int* iout, constant int* d, uint2 pos [[thread_position_in_grid]]) {
  // one thread per (input slot i, atom n): the outputs that read slot i are iout[iptr[i] .. iptr[i + 1]), as
  // 2 * o (slot i is the activated input of o) or 2 * o + 1 (slot i is the gated input of o); one write, no atomics
  const int i = pos.x, n = pos.y;
  device const float* xn = x + n * d[0];
  device const float* ob = obar + n * d[1];
  float acc = 0.0f;
  for (int k = iptr[i]; k < iptr[i + 1]; ++k) {
    const int o = iout[k] >> 1, s = src[o], g = gated[o], c = code[o];
    if (iout[k] & 1) acc += cst[o] * act(c, xn[s]) * ob[o];
    else acc += cst[o] * dact(c, xn[s]) * ob[o] * (g >= 0 ? xn[g] : 1.0f);
  }
  xbar[n * d[0] + i] = acc;
}
"""  # noqa: E501


class GateTables:
    def __init__(self, src, gated, code, cst, n_in, nout, device):
        def ti(a):
            return torch.tensor(a, dtype=torch.int32, device=device)

        self.tables = (
            ti(src),
            ti(gated),
            ti(code),
            torch.tensor(cst, dtype=torch.float32, device=device),
        )
        self.dims = ti([n_in, nout])
        self.n_in, self.nout = n_in, nout
        # inverse tables for the backward: each input slot and the outputs reading it
        reads = [[] for _ in range(n_in)]
        for o, (a, g) in enumerate(zip(src, gated)):
            reads[a].append(2 * o)
            if g >= 0:
                reads[g].append(2 * o + 1)
        self.inverse = (
            ti(np.cumsum([0] + [len(r) for r in reads])),
            ti([k for r in reads for k in r] or [0]),
        )


class GateApply(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, T: GateTables):
        _check_int32('gate kernel', x.shape[0] * max(T.n_in, T.nout))
        _check_inputs('gate kernel', (x, (x.shape[0], T.n_in)))
        x = x.contiguous()
        ctx.save_for_backward(x)
        ctx.T = T
        out = x.new_empty((x.shape[0], T.nout))
        if x.shape[0] > 0:  # no launch on an empty grid
            _lib(_GATE_SHADER).gate_fwd(
                out, x, *T.tables, T.dims, threads=(T.nout, x.shape[0])
            )
        return out

    @staticmethod
    def backward(ctx, obar):
        _first_order_only()
        (x,) = ctx.saved_tensors
        T = ctx.T
        xbar = x.new_empty(x.shape)
        if x.shape[0] > 0:
            _lib(_GATE_SHADER).gate_adj(
                xbar,
                obar.contiguous(),
                x,
                *T.tables,
                *T.inverse,
                T.dims,
                threads=(T.n_in, x.shape[0]),
            )
        return xbar, None
