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
sevenn patch_lammps ./lammps
cd lammps && mkdir build && cd build
cmake ../cmake -DBUILD_MPI=no -DBUILD_OMP=no && make -j 8
```

Plugin for `pip install lammps`, from an installed SevenNet:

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

ZrO2, energy, forces and stress per ASE call (ms): the median of 10 calls after 3 warm-up calls,
averaged over two runs on the GPU (one on the CPU); MacBook Pro M5 Pro (48 GB), PyTorch 2.14.1.
Fused: this release; e3nn on the GPU and the CPU: the reference code, unchanged since 0.3.3 and
measured with it:

| Model, atoms | fused | e3nn on GPU | CPU |
|---|---|---|---|
| 7net-0, 96 | 12.7 | 145 | 271 |
| 7net-0, 768 | 33.3 | 1,011 | |
| 7net-l3i5, 96 | 17.3 | 380 | 693 |
| 7net-l3i5, 768 | 60.5 | > 20 GB | |
| SevenNet-PM-S, 96 | 14.1 | 254 | 488 |
| SevenNet-PM-S, 768 | 43.6 | > 20 GB | |

"> 20 GB": stopped at the memory cap of the measurement; empty: not measured. Training numbers:
`examples/apple_gpu/README.md`.

## Chunked radial weights (larger systems)

A force call keeps the per-edge weights of every convolution for its backward pass, and at large
sizes they dominate its memory. With `SEVENN_MPS_RADIAL_CHUNK` set, each convolution keeps only the
radial basis and runs its radial network per chunk of edges, again in the backward pass: the peak
memory of a force call falls by 74-87%, for 7-46% more time while memory is plentiful.

| `SEVENN_MPS_RADIAL_CHUNK` | Effect |
|---|---|
| unset, `0` or `off` | off (default) |
| `on` | every convolution chunked, in chunks of 32,769 edges |
| a number | chunks of that many edges (so `1` means one-edge chunks, not "on") |
| `auto` | a convolution keeps the usual path while the radial tensors it keeps fit in a per-call budget, `SEVENN_MPS_RADIAL_KEEP` (default 0.1) times `torch.mps.recommended_max_memory()` (times `PYTORCH_MPS_HIGH_WATERMARK_RATIO` when that is below 1); the others are chunked, in chunks sized to `SEVENN_MPS_RADIAL_CHUNK_BUDGET` (default 0.05 of the same memory) |

The budgets count the radial tensors only; they do not bound the peak memory of a call. Chunking
covers eval mode and first derivatives (energy, forces, stress, polar heads), which is what MD and
inference need; train mode keeps the usual path, and second derivatives raise an error. On an M5
Pro within 24 GB of process memory, `auto` raised the largest force call from 4,116 to 20,736
atoms (SevenNet-PM-S), from 8,748 to 26,364 (7net-0) and from 768 to 2,592 (7net-omni). The same
scheme for NVIDIA GPUs, training included, is [LeChunk](https://github.com/AugustinLu/lechunk).

## Limits

- Eval mode: linear, self-connection and gate layers give first derivatives only, and linear and
  self-connection layers treat their weights as constants (forces, stress and training are complete; for other parameter
  gradients use train mode or the CPU).
- 32-bit indices: a graph above about 2^31 elements per kernel buffer is refused.
- Autocast keeps the reference code.
