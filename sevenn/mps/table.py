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
  compile). `sevenn train` keeps the exact networks, unchunked.
- radial_table=True: every convolution, on any device (a model instance is copied
  first). False: exact networks.
- On the Apple GPU the environment variable SEVENN_MPS_RADIAL_TABLE is read when
  radial_table is None: unset or '': the default; '0' or 'off': off; 'on': on with
  the default knots; a number >= 2: on with that many knots. radial_knots takes
  precedence over its knots. LAMMPS (pair_style e3gnn on the Mac) goes through the
  calculator.

Knots on the Apple GPU: a uniform grid with a 0.01 A step from radial_r_min to the
cutoff (501 knots for a 5 A cutoff, 601 for 6 A). It is five steps of upstream's
current grid (0.002 A from 0, MDIL-SNU/SevenNet#356; the copy of radial_table.py
here still defaults to 2,048 knots), so with radial_r_min = 0 and a cutoff in 0.01 A
every knot is one of upstream's, and an XPLOR r_on given in 0.01 A (7net-0,
7net-omni) is a knot (the second derivative of the weights jumps there). The
kernels read the table rows in random order of r; such reads beat the per-edge
weight array only while a table is a few MB. In float32 the forces, stress and Born
charges of this grid are as close to the float64 radial network as those of
upstream's grid and of the float32 network itself (M5 Pro, five models). The finer
grid matters for autograd second derivatives (Hessians), whose table error falls
only as the square of the step. A custom checkpoint whose r_on is off this grid keeps
the exact networks under the implicit default (warned); radial_table=True tabulates
it with a warning. An explicit radial_knots is used as given.

Scope: eval mode, first derivatives (energy, forces, stress, the Polar heads).
Train mode and the reference e3nn code run the table's own PyTorch code
(RadialTableD2 below: upstream's RadialTable with second derivatives);
create_graph raises in the kernels. The table is built once, when the calculator
is made, from the weights at that time."""

import os
import warnings
from math import ceil
from typing import Optional, Tuple

import torch

from sevenn._const import DEFAULT_RADIAL_TABLE_KNOTS
from sevenn.nn.radial_table import RadialTable  # noqa: F401
from sevenn.nn.radial_table_d2 import (  # noqa: F401
    RadialTableD2,
    second_order_tables,
    tabulate_radial_atomic,
)

ENV = 'SEVENN_MPS_RADIAL_TABLE'
DEFAULT_MPS_STEP = 0.01  # angstrom: five of upstream's 0.002 A steps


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


def off_grid_r_on(model, r_min: float, knots: int) -> Optional[float]:
    """r_on of the cutoff function (XPLOR) when it lies inside (r_min, cutoff) but
    not on a knot of the uniform knots-knot grid on [r_min, cutoff]; else None.
    The second derivative of the weights jumps at r_on, so a cubic interval
    across it fits worse there (7net-0, 512 knots: forces off by 2-8e-5 eV/A)."""
    cutoff = float(model.cutoff)
    cut = getattr(model._modules.get('edge_embedding'), 'cutoff_function', None)
    r_on = getattr(cut, 'r_on', None)
    if r_on is None or not r_min < float(r_on) < cutoff:
        return None
    n = (float(r_on) - r_min) * (knots - 1) / (cutoff - r_min)
    return None if abs(n - round(n)) <= 1e-6 else float(r_on)


def step_knots(
    model, r_min: float, step: float = DEFAULT_MPS_STEP, warn: bool = True
) -> int:
    """Knots of the uniform grid on [r_min, cutoff] with spacing step: a whole
    number of steps, one interval more (spacing a little below step) when the
    cutoff is not a multiple of step past r_min. Warns (warn=True) when the cutoff
    function's r_on (XPLOR) is not on a knot."""
    cutoff = float(model.cutoff)
    knots = max(1, ceil(round((cutoff - r_min) / step, 9))) + 1
    r_on = off_grid_r_on(model, r_min, knots)
    if warn and r_on is not None:
        warnings.warn(
            f'radial table: r_on = {r_on} of the cutoff function is not '
            f'on a knot of the {knots}-knot grid on [{r_min}, {cutoff}]; forces '
            'may be off there (7net-0, 512 knots: 2-8e-5 eV/A), pass '
            'radial_knots or radial_r_min to put it on one'
        )
    return knots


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
    return step_knots(model, r_min)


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
    for the convolutions that run the fused kernels (every=True: for all of them
    except those whose table kernels do not compile). every=False is the
    calculator's implicit default: with knots None, an XPLOR r_on off the default
    grid keeps the exact networks (warned); every=True tabulates and warns.
    All or nothing: a fit that fails leaves the radial networks as they were.
    The tables are fitted in float64 on the CPU, as upstream does (MPS has no
    float64): the model leaves the Apple GPU, which undoes the switch, and comes
    back, which switches it again with the tables. Returns the knots, or 0 when
    nothing was tabulated (the reference code, no fused convolution, a convolution
    whose table kernels do not compile keeps its exact network)."""
    from sevenn.nn.radial_table import _convolutions, supports_radial_table

    from .kernels import _lib

    if not supports_radial_table(model):
        return 0
    cutoff = float(model.cutoff)
    if not 0 <= r_min < cutoff:
        raise ValueError(f'radial_r_min must be in [0, {cutoff})')
    if knots is not None and knots < 2:
        raise ValueError('radial_knots must be at least 2')
    convs = dict(_convolutions(model))
    fused, failed = set(), set()
    for name in fused_convolution_names(model):
        # table kernels compile on first use: compile them before the network goes
        try:
            _lib(convs[name]._kernels.src_tab)
            fused.add(name)
        except RuntimeError as e:
            failed.add(name)
            warnings.warn(
                f'{name} keeps its exact radial network: the radial-table kernels '
                f'did not compile: {e}'
            )
    if not fused and not every:
        return 0
    if knots is None:
        knots = step_knots(model, r_min, warn=every)
        r_on = off_grid_r_on(model, r_min, knots)
        if r_on is not None and not every:
            # the implicit default does not fit a cubic across r_on (where d2w/dr2
            # jumps): a custom cutoff whose r_on is off the grid stays exact
            warnings.warn(
                f'radial table: r_on = {r_on} of the cutoff function is not on a '
                f'knot of the default {knots}-knot grid on [{r_min}, {cutoff}], so '
                'the radial networks stay exact; to tabulate, pass radial_knots '
                '(and radial_r_min) that put r_on on a knot'
            )
            return 0
    # every=True: the reference-code convolutions too, but never one whose table
    # kernels failed (its eval forward would call them)
    others = sorted(failed) if every else [n for n in convs if n not in fused]
    if len(others) == len(convs):
        return 0
    device, training = next(model.parameters()).device, model.training
    try:
        model.to(
            'cpu'
        )  # leaving the Apple GPU undoes the switch (sevenn/mps/runtime.py)
        tabulate_radial_atomic(model, knots, r_min, exclude=others)
        second_order_tables(model)
    finally:  # on an error too: back on the device, mode kept, switched again
        model.to(device)
        model.train(training)
    return knots
