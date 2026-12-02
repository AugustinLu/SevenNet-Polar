# Apple GPU (MPS)

On a Mac with Apple silicon, SevenNet runs on the GPU through PyTorch's MPS backend. Moving a
model to `mps` switches the e3nn layers to fused Metal kernels and pads edge lists so that the
GPU sees few tensor shapes. Nothing else changes in the inputs or the commands.

## Requirements

- macOS on Apple silicon, PyTorch 2.7 or later (2.6 runs the reference e3nn code on the GPU). This release is
  tested on PyTorch 2.14 and 2.15; SevenNet-Polar 0.3 was tested on 2.10 to 2.15, and on 2.7 to 2.9 it ran
  checkpoints, but a model on the GPU could not be deep-copied.
- float32: MPS has no float64. Shift and scale stored in float64 are converted when the model
  moves to the GPU, so results agree with the CPU to float32 precision, not bit for bit.

## Usage

```python
from sevenn.calculator import SevenNetCalculator

calc = SevenNetCalculator('7net-0', device='mps')   # or device='auto' on a Mac without CUDA
```

```bash
sevenn inference --device mps 7net-0 structures.extxyz
sevenn train input.yaml        # with device: mps under train
```

`Trainer`, `sevenn.scripts.inference.inference` and user scripts behave the same way: the
switch happens in `model.to('mps')`, and `model.to('cpu')` undoes it; parameters converted to
float32 stay float32. A model instance given to the calculator is changed in place.

## Selection and opt-out

| Request | Result |
|---|---|
| `device='cpu'` | CPU; the Apple GPU code is not imported |
| `device='mps'` | Apple GPU, fused kernels where supported; edge padding when every convolution is fused |
| `device='mps'` and `SEVENN_DISABLE_MPS=1` | Apple GPU, reference e3nn code, no padding |
| `device='auto'`, no CUDA | Apple GPU if this PyTorch can run on it (2.6 or later), else CPU; CPU with `SEVENN_DISABLE_MPS=1`, and for a deployed TorchScript model |
| `device='auto'`, CUDA available | CUDA |
| model built with cuEquivariance, FlashTP or OpenEquivariance, moved to `mps` | error |

`SEVENN_DISABLE_MPS` accepts `1`, `true` or `yes`. Modules the kernels do not cover keep the
e3nn code on the GPU with a warning; nothing moves to the CPU, unless `PYTORCH_ENABLE_MPS_FALLBACK=1`
is set, which lets PyTorch run operations on the CPU silently (SevenNet warns about it).

## LAMMPS

TorchScript cannot hold the Metal kernels, so the Apple GPU pair style runs the model in
Python and loads the checkpoint itself: there is no `sevenn get_model` step. It is serial
(one MPI rank) and takes `pair_style e3gnn` with
`pair_coeff * * checkpoint.pth [modal NAME] element1 element2 ...`.

Patched build: on a Mac with an Apple GPU, `sevenn patch_lammps` installs this pair style in
place of the TorchScript ones, also for a CPU build (`SEVENN_DISABLE_MPS=1` keeps the TorchScript
pair styles, which take deployed `.pt` models). The binary uses the Python environment that ran
the patch.

```bash
git clone -b stable_22Jul2025_update4 --depth 1 https://github.com/lammps/lammps.git lammps
sevenn patch_lammps ./lammps
cd lammps && mkdir build && cd build
cmake ../cmake -DBUILD_MPI=no -DBUILD_OMP=no && make -j 8
```

Plugin for `pip install lammps mpich`, from an installed SevenNet (needs `clang++` and a Python with
a shared `libpython`, as conda and Homebrew Pythons have):

```bash
SRC="$(python -c "import sevenn.mps.lammps.patch as p; print(p.SRC)")"
bash "$SRC/build_plugin.sh" python
export LAMMPS_PLUGIN_PATH="$SRC"
```

The plugin is built next to its sources, so the installed package must be writable. The pair
style refuses what it cannot honour: several MPI ranks, units other than `metal`,
`neigh_modify exclude` and `include`, `pair_style hybrid` and `hybrid/overlay`, deployed `.pt`
files; per-atom stress is not available.

## Performance

ZrO2 cells (the 12-atom cell repeated, rattled), MacBook Pro M5 Pro (48 GB), PyTorch 2.14.1, 24 GB
limit on process memory. Columns by version: e3nn on the GPU is the reference code (0.2, or any
version with `SEVENN_DISABLE_MPS=1`); 0.3 to 0.3.3 run the same kernels at the same speed (0.3.1
fixed an NVIDIA pair style, 0.3.2 padded training batches, 0.3.3 moved the code into one
subpackage), measured with 0.3.3.

Energy, forces and stress per ASE call (ms): the median of 10 calls after 3 warm-up calls, averaged
over two runs on the GPU; one run on the CPU. 7net-omni uses its `mpa` modality.

| Model, atoms | CPU | e3nn on GPU | 0.3 to 0.3.3 | 0.3.4 |
|---|---|---|---|---|
| 7net-0, 96 | 240 | 146 | 16.0 | 12.2 |
| 7net-0, 768 |  | 1,002 | 63.2 | 33.6 |
| 7net-0, 1,500 |  |  | 126 | 60.8 |
| 7net-l3i5, 96 | 656 | 368 | 22.1 | 17.7 |
| 7net-l3i5, 768 |  | > 24 GB | 103 | 61.6 |
| 7net-l3i5, 1,500 |  |  | 192 | 110 |
| 7net-omni, 96 | 2,482 | 1,150 | 46.9 | 30.9 |
| 7net-omni, 768 |  | > 24 GB | 275 | 151 |
| 7net-omni, 1,500 |  |  | > 24 GB | > 24 GB |
| SevenNet-PM-S, 96 | 459 | 252 | 19.2 | 15.5 |
| SevenNet-PM-S, 768 |  | 1,764 | 72.9 | 44.5 |
| SevenNet-PM-S, 1,500 |  |  | 135 | 76.8 |
| SevenNet-PM-M, 96 | 3,298 | 1,478 | 53.6 | 26.1 |
| SevenNet-PM-M, 768 |  | > 24 GB | 408 | 162 |
| SevenNet-PM-M, 1,500 |  |  | > 24 GB | > 24 GB |

Largest force call (atoms) that ran within the 24 GB limit, one run per size, on the ladder 96, 324,
768, 1,500, 2,592, 4,116, 6,144, 8,748, 12,000, 15,972, 20,736, 26,364, ...: the next size stopped.
SevenNet-PM-S, 7net-0 and 7net-omni from a benchmark of 27-28 November, 7net-l3i5 and SevenNet-PM-M
from 1 December; another load on the machine gives other limits.

| Model | e3nn on GPU | 0.3 to 0.3.3 | 0.3.4 | 0.3.4, `SEVENN_MPS_RADIAL_CHUNK=auto` |
|---|---|---|---|---|
| 7net-0 | 768 | 6,144 | 8,748 | 26,364 |
| 7net-l3i5 | 324 | 4,116 | 4,116 | 12,000 |
| 7net-omni | 96 | 768 | 768 | 2,592 |
| SevenNet-PM-S | 768 | 4,116 | 4,116 | 20,736 |
| SevenNet-PM-M | 96 | 768 | 768 | 1,500 |

"> 24 GB": stopped at the memory limit; empty: not measured. Training numbers:
`examples/apple_gpu/README.md`.

## Chunked radial weights (larger systems)

A force call keeps the per-edge weights of every convolution for its backward pass, and at large
sizes they dominate its memory. With `SEVENN_MPS_RADIAL_CHUNK` set, each convolution keeps only the
radial basis and runs its radial network per chunk of edges, again in the backward pass. With `on`,
in force calls on an M5 Pro (SevenNet-PM-S at 4,116 atoms, SevenNet-PM-M 1,500, 7net-0 8,748,
7net-l3i5 4,116, 7net-omni 1,500), PyTorch's peak allocation fell by 74-87% and the GPU memory
pool by 48-80%, for 7-46% more time; process memory, which the size table above counts, falls
less, because the radial tensors are only part of it.

| `SEVENN_MPS_RADIAL_CHUNK` | Effect |
|---|---|
| unset, `0` or `off` | off (default) |
| `on` | chunks of 32,769 edges; a graph with at most that many edges runs the usual path |
| a number | chunks of that many edges, likewise (so `1` means one-edge chunks, not "on") |
| `auto` | a convolution keeps the usual path while the radial tensors it keeps fit in a per-call budget, `SEVENN_MPS_RADIAL_KEEP` (default 0.1) times `torch.mps.recommended_max_memory()` (times `PYTORCH_MPS_HIGH_WATERMARK_RATIO` when that is between 0 and 1); the others are chunked, also small ones, in chunks of 8,192 to 32,769 edges sized to `SEVENN_MPS_RADIAL_CHUNK_BUDGET` (default 0.05 of the same memory) |

The budgets count the radial tensors only; they do not bound the peak memory of a call, and they
assume one model call at a time. Chunking covers eval mode and first derivatives (energy, forces, stress, polar heads), which is what MD and
inference need; train mode keeps the usual path, and second derivatives raise an error. The
largest sizes with `auto` are in the Performance section. The same
scheme for NVIDIA GPUs, training included, is [LeChunk](https://github.com/AugustinLu/lechunk).

## Radial tables

On the Apple GPU, a calculator built from a checkpoint reads each convolution's radial network
from a cubic table inside the fused kernels (upstream SevenNet's `sevenn/nn/radial_table.py`):
faster calls, much less memory, and so much larger systems; forces stay within about 1e-5 eV/A
of the exact networks. `SevenNetCalculator(..., radial_table=False)` or
`SEVENN_MPS_RADIAL_TABLE=off` keeps the exact networks; `radial_knots` sets the table size. The
default on the Apple GPU is a 0.01 A knot step from `radial_r_min` (0 by default) to the cutoff
(501 knots for a 5 A cutoff, 601 for 6 A; upstream uses 0.002 A), so an XPLOR `cutoff_on` given in
0.01 A is a knot; below `radial_r_min` the first cubic extrapolates. With it,
forces, stress and Born charges are as close to the float64 networks as with upstream's grid and
as the float32 networks themselves (about 5e-6 eV/A on an M5 Pro, five models). Hessians by
autograd through the tables carry the table's second-derivative error, up to about 1e-3 eV/A^2
(Gamma phonon frequencies within about 1e-3 THz): for them, build the calculator with
`radial_table=False`, or with `radial_knots` for a 0.002 A step (3,001 knots for a 6 A cutoff,
2-3e-5 eV/A^2, as the float32 networks). Tables are for inference: `sevenn train` never uses
them, but in a calculator's model they replace the radial networks, in train mode too; build the
calculator with `radial_table=False` to train from its model or save it.
`SEVENN_MPS_RADIAL_CHUNK` (chunked radial weights, eval mode only) and the tables go together:
chunking applies to the convolutions that are not tabulated.

## Limits

- Eval mode: linear, self-connection and gate layers give first derivatives only, and linear and
  self-connection layers treat their weights as constants (forces, stress and training are complete; for other parameter
  gradients use train mode or the CPU).
- Radial tables: the table kernels give first derivatives only and refuse `create_graph` (see
  Radial tables).
- 32-bit indices: a graph above about 2^31 elements per kernel buffer is refused.
- Autocast keeps the reference code.
