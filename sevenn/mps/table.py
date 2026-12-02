"""Radial networks as tables on the Apple GPU, read inside the fused convolution
kernels (eval).

The tables are upstream SevenNet's (sevenn/nn/radial_table.py, imported
unchanged): each convolution's radial MLP, with the convolution denominator folded
in, fitted in float64 to a cubic Hermite table over r. On the Apple GPU the fused
convolution kernels (kernels.generate_msl with table=True) interpolate each edge's
weights from it, one 16-byte row of 4 coefficients per weight, and contract dE/dw
with dw/dr in the backward kernel, as upstream's CUDA kernels do: no per-edge
weights (E x nw), no weight gradient and no radial network in calculator calls and
MD, and so no chunking needed.

Calculator (SevenNetCalculator(radial_table=..., radial_knots=...,
radial_r_min=...), upstream's argument names):
- radial_table=None (default): on the Apple GPU, tables for a checkpoint (name or
  path) whose radial networks can be tabulated, for the convolutions that run the
  fused kernels (decided after the model is switched); a model instance, the
  reference e3nn code (SEVENN_DISABLE_MPS=1) and other devices keep the exact
  networks. SEVENN_MPS_RADIAL_CHUNK does not change this: tables and chunking go
  together, chunking (eval mode only) applying to the convolutions that are not
  tabulated (radial_table=False; a convolution whose table kernels do not
  compile). Training keeps the exact networks, unchunked.
- radial_table=True: every convolution, on any device (a model instance is copied
  first). False: exact networks.
- On the Apple GPU the environment variable SEVENN_MPS_RADIAL_TABLE is read when
  radial_table is None: unset or '': the default; '0' or 'off': off; 'on': on with
  the default knots; a number >= 2: on with that many knots. radial_knots takes
  precedence over its knots. LAMMPS (pair_style e3gnn on the Mac) goes through the
  calculator.

Knots on the Apple GPU: 512 by default (upstream: 2,048). The kernels read the
table rows in random order of r; such reads beat the per-edge weight array only
while a table is a few MB, and 512 knots give forces as close to the float64
radial network as the float32 network itself. For an XPLOR cutoff (7net-0,
7net-omni) the second derivative of the weights jumps at r_on, so the default
count is moved to the nearest one that puts r_on on a knot of upstream's uniform
grid (511 for 7net-0, 517 for 7net-omni). An explicit radial_knots is used as
given.

Scope: eval mode, first derivatives (energy, forces, stress, the Polar heads).
Train mode and the reference e3nn code run the table's own PyTorch code
(RadialTableD2 below: upstream's RadialTable with second derivatives);
create_graph raises in the kernels. The table is built once, when the calculator
is made, from the weights at that time."""

import os
import warnings
from fractions import Fraction
from typing import Optional, Tuple

import torch

from sevenn._const import DEFAULT_RADIAL_TABLE_KNOTS
from sevenn.nn.radial_table import RadialTable  # noqa: F401
from sevenn.nn.radial_table_d2 import (  # noqa: F401
    RadialTableD2,
    second_order_tables,
)

ENV = 'SEVENN_MPS_RADIAL_TABLE'
DEFAULT_MPS_KNOTS = 512


def table_from_env() -> Tuple[Optional[bool], Optional[int]]:
    """(on, knots or None for the default) from SEVENN_MPS_RADIAL_TABLE; on is None
    when the variable is unset or empty (the calculator's default applies). Other
    values are an error."""
    v = os.environ.get(ENV, '').strip().lower()
    if v == '':
        return None, None
    if v in ('0', 'off'):
        return False, None
    if v == 'on':
        return True, None
    try:
        n = int(v)
    except ValueError:
        n = -1
    if n < 2:
        raise ValueError(
            f"{ENV}={os.environ[ENV]!r}: expected 'on', 'off' or a number of "
            'knots (at least 2)'
        )
    return True, n


def aligned_knots(model, knots: int, r_min: float) -> int:
    """knots, moved to the nearest count whose uniform grid on [r_min, cutoff] has a
    knot at the cutoff function's r_on (XPLOR), when r_on divides the interval in
    a simple ratio; otherwise knots unchanged."""
    cut = getattr(model._modules.get('edge_embedding'), 'cutoff_function', None)
    r_on, cutoff = getattr(cut, 'r_on', None), float(
        getattr(model, 'cutoff', 0.0) or 0.0
    )
    if r_on is None or not r_min < float(r_on) < cutoff:
        return knots
    ratio = (float(r_on) - r_min) / (cutoff - r_min)
    q = Fraction(ratio).limit_denominator(64)
    if abs(float(q) - ratio) > 1e-9:
        warnings.warn(
            f'radial table: r_on = {float(r_on)} of the cutoff function is not on '
            f'a knot of the {knots}-knot grid on [{r_min}, {cutoff}] (no simple '
            'ratio); forces may be off there (7net-0, 512 knots: 2-8e-5 eV/A), '
            f'pass radial_knots or radial_r_min to align it'
        )
        return knots
    d = q.denominator
    return max(d, round((knots - 1) / d) * d) + 1


def choose(
    radial_table: Optional[bool],
    radial_knots: Optional[int],
    device_type: str,
    default: bool = False,
) -> Tuple[bool, Optional[int], bool]:
    """(tabulate, knots or None for the device default, asked) from the calculator
    arguments, on the Apple GPU the environment, and the calculator's default;
    asked is False when only the default turned it on."""
    # the variable is read only when the argument leaves the choice open (an
    # invalid value is then an error)
    env_on, env_knots = (
        table_from_env()
        if device_type == 'mps' and radial_table is None
        else (None, None)
    )
    asked = radial_table if radial_table is not None else env_on
    on = default if asked is None else bool(asked)
    knots = radial_knots if radial_knots is not None else env_knots
    if on and knots is not None and knots < 2:
        raise ValueError('radial_knots must be at least 2')
    return on, knots, asked is not None


def default_knots(model, device_type: str, r_min: float) -> int:
    if device_type != 'mps':
        return DEFAULT_RADIAL_TABLE_KNOTS
    return aligned_knots(model, DEFAULT_MPS_KNOTS, r_min)


def fused_convolution_names(model):
    """Names of the convolutions of model that run the fused Metal kernels."""
    from sevenn.nn.radial_table import _convolutions

    from .modules import FusedConvolution

    return [
        name
        for name, conv in _convolutions(model)
        if isinstance(conv, FusedConvolution)
    ]


def tabulate(model, knots: Optional[int], r_min: float, every: bool = False) -> int:
    """Radial tables for a model prepared on the Apple GPU (model.to('mps') done):
    for the convolutions that run the fused kernels (every=True: for all of them).
    The tables are fitted in float64 on the CPU, as upstream does (MPS has no
    float64): the model leaves the Apple GPU, which undoes the switch, and comes
    back, which switches it again with the tables. Returns the knots, or 0 when
    nothing was tabulated (the reference code, no fused convolution, a convolution
    whose table kernels do not compile keeps its exact network)."""
    from sevenn.nn.radial_table import (
        _convolutions,
        supports_radial_table,
        tabulate_radial,
    )

    from .kernels import _lib

    if not supports_radial_table(model):
        return 0
    cutoff = float(model.cutoff)
    if not 0 <= r_min < cutoff:
        raise ValueError(f'radial_r_min must be in [0, {cutoff})')
    if knots is not None and knots < 2:
        raise ValueError('radial_knots must be at least 2')
    convs = dict(_convolutions(model))
    fused = set()
    for name in fused_convolution_names(model):
        # table kernels compile on first use: compile them before the network goes
        try:
            _lib(convs[name]._kernels.src_tab)
            fused.add(name)
        except RuntimeError as e:
            warnings.warn(
                f'{name} keeps its exact radial network: the radial-table kernels '
                f'did not compile: {e}'
            )
    if not fused and not every:
        return 0
    if knots is None:
        knots = default_knots(model, 'mps', r_min)
    others = [] if every else [name for name in convs if name not in fused]
    device, training = next(model.parameters()).device, model.training
    try:
        model.to(
            'cpu'
        )  # leaving the Apple GPU undoes the switch (sevenn/mps/runtime.py)
        tabulate_radial(model, knots, r_min, exclude=others)
        second_order_tables(model)
    finally:  # on an error too: back on the device, mode kept, switched again
        model.to(device)
        model.train(training)
    return knots
