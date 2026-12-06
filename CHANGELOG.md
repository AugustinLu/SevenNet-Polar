# Changelog
All notable changes to this project will be documented in this file.

## [SevenNet-Polar 0.3.6] - 2026-12-06
Fixes: `e3gnn/parallel` with CUDA-aware MPI, Apple GPU calls sharing one model, and safety fixes
for the radial tables.

### Fixed
- **`e3gnn/parallel` with CUDA-aware MPI** (the 0.3.5 known issue): the forward and reverse
  communication of the GNN messages now waits for the GPU before MPI reads a send buffer, and
  after each unpack before the next swap's receive overwrites its buffer. Forces were slightly
  wrong, and different from run to run, when LAMMPS exchanged ghost atoms in more than one swap
  per direction (a subdomain narrower than the pair cutoff plus the neighbor skin, which needs a
  non-periodic direction). The comm buffers are now sized for the messages (`x_dim` floats per
  atom), and a failed `cudaMalloc` is an error. GH200, slab split in plane over 3 ranks
  (2 swaps per direction): before the fix, with the pair styles of 0.3.3 and 0.3.4/0.3.5, 10 of
  11 runs gave forces off by 1.6-2.4e-4 eV/A on 7 to 22 of 256 atoms; after the fix, 5 of 5
  runs were within 3e-7 eV/A of ASE, and the LAMMPS test of this case passed 6 times in 6.
  Time per MD step and rank-0 peak memory unchanged on 8 nodes.
- **Apple GPU radial tables, custom cutoffs**: a checkpoint whose XPLOR `cutoff_on` is not a
  knot of the default 0.01 A grid now keeps the exact radial networks by default, with a
  warning; before, it was tabulated with a warning, and the forces near `cutoff_on` were further
  from the exact networks than the tables' usual error. `radial_knots` (and `radial_r_min`) that
  put `cutoff_on` on a knot tabulate it; `radial_table=True` tabulates it with the warning. The
  shipped checkpoints have `cutoff_on` on a knot and are not changed.
- **Tables made with `kernel=True`** (upstream's CUDA-kernel path) in a model given to the
  calculator: off CUDA they now have second derivatives in r, as the `kernel=False` tables have
  since 0.3.5; on CUDA their kernels raise an error under `create_graph` instead of leaving
  d2w/dr2 out.
- **A radial-table fit that fails part way on the Apple GPU** (`sevenn.mps.table.tabulate`)
  leaves every convolution with its radial network, its input and its denominator flag. Before,
  the convolutions fitted first kept their tables, and the one that failed could keep its
  denominator marked as folded while no table applied it. The calculator raised the error and
  returned no model, so only direct callers saw this.
- **Apple GPU**: the knot coordinates of a call (8 bytes per edge) are also dropped after a
  forward pass that raised an error.
- **Apple GPU, a call made while another runs on the same prepared model** (for example from a
  forward hook): the edge plan a forward pass gets (the sorted edge list its convolutions
  share) is now built once and never changed, and the count of pad edges travels with the
  padded edge list instead of being kept on the model; the chunk plans and the
  `SEVENN_MPS_RADIAL_CHUNK=auto` budget belong to each call too. Before, the inner call
  rebuilt the plan in place, and the outer call's next convolution used the inner call's edges
  when the atom and padded edge counts were the same: wrong energy, forces and stress, with no
  error. One call after another, as in MD and the calculator, was not affected. A forward pass
  that raises now also gives the caller's graph back without its pad edges, and a prepared
  model pickled by 0.3.5 loads with an empty edge plan.

## [SevenNet-Polar 0.3.5] - 2026-12-02
Radial networks as tables on the Apple GPU, for inference, by default for checkpoints.

### Added
- **Upstream SevenNet's tabulated radial networks**, `sevenn/nn/radial_table.py`, included
  unchanged from MDIL-SNU/SevenNet `main` (Yutack Park, Jinmu You), with its two constants and
  the convolution's `denominator_folded`: each radial network, with the convolution denominator
  folded in, fitted in float64 to a cubic Hermite table over r. `SevenNetCalculator` takes
  upstream's arguments `radial_table`, `radial_knots` and `radial_r_min`.
- **Apple GPU: the fused convolution kernels read the tables** (`sevenn/mps/table.py`): one
  16-byte row of cubic coefficients per weight, interpolated in the kernel; the backward kernel
  contracts dE/dw with dw/dr, as upstream's CUDA kernels do. No radial network, no per-edge
  weights and no weight gradient in calculator calls, MD and LAMMPS. On by default for a
  checkpoint (name or path) on the Apple GPU; `radial_table=False` or
  `SEVENN_MPS_RADIAL_TABLE=off` keeps the exact networks, `SEVENN_MPS_RADIAL_TABLE=<knots>` sets
  the knots. Knots every 0.01 A from `radial_r_min` (0 by default) to the cutoff (501 for a 5 A
  cutoff, 601 for 6 A; upstream: 0.002 A), so an XPLOR r_on given in 0.01 A is a knot when the
  cutoff and `radial_r_min` are too; forces, stress and Born charges are as close to the float64
  networks as with upstream's grid. Eval mode and first derivatives. `sevenn train` never uses
  tables; in a calculator's model the tables replace the radial networks, in train mode too, so
  build it with `radial_table=False` to train from it or save it. Hessians by autograd through
  the tables are within about 1e-3 eV/A^2 at this grid: use `radial_table=False` (or a 0.002 A
  grid through `radial_knots`) for them, in train mode on the Apple GPU. M5 Pro, ZrO2, against
  the 0.3.4 release in the same run: ASE step 1.1-1.5x faster (96 to 768 atoms); MD 1.4-1.5x at
  768 atoms (SevenNet-PM-S, 7net-0, 7net-omni) and 1.6x at 2,592 atoms (SevenNet-PM-S), with MPS
  memory at the end of MD at 768 atoms down from 2.2-2.3 to 0.2 GB (7net-omni: 8.8 to 2.2 GB);
  at 6,144 atoms 2.1x faster than 0.3.4 with chunked radial weights (SevenNet-PM-S). Largest
  force call within 24 GB: SevenNet-PM-S 58,956 atoms (0.3.4 chunked: 20,736), 7net-0 69,984
  (26,364), 7net-omni 12,000 (2,592). Mac mini M2 (8 GB): SevenNet-PM-S and 7net-0 up to 6,144
  atoms within 5 GB (0.3.4: 324 and 768), and 7net-omni at 96 atoms (0.3.4: none); the user
  guide has both machines. Forces agree with the CPU to 1e-5 eV/A, as the exact networks do.
- `sevenn/nn/radial_table_d2.py`: upstream's tables with second derivatives in r (below).

### Changed
- **Apple GPU results move slightly by default:** with the tables, forces stay within about
  1e-5 eV/A of the exact networks; `radial_table=False` or `SEVENN_MPS_RADIAL_TABLE=off` runs the
  0.3.4 code. CPU and CUDA keep the exact networks unless `radial_table=True`, and so does a
  model instance given to the calculator.
- **Tables and chunking go together.** `SEVENN_MPS_RADIAL_CHUNK` does not turn the default
  tables off: tabulated convolutions have no per-edge weights to chunk, and chunking applies to
  the exact networks of the other convolutions in eval mode (`radial_table=False`, a model
  instance, a convolution whose table kernels do not compile). `sevenn train` keeps the exact
  networks, unchunked (chunking is eval mode only).

### Fixed
- **Second derivatives of the tables.** Upstream's table code treats t as a constant in its
  backward, so under `create_graph` d2w/dr2 is missing without an error. The calculator converts
  the tables of its model, on every device, to `RadialTableD2`, the same module with a backward
  that is differentiable in r; upstream's CUDA-kernel tables (`kernel=True`) of a model
  tabulated before it reaches the calculator keep their first-order backward. The Metal table
  kernels have first derivatives only and raise an error under `create_graph`.

### Known issues
- **`e3gnn/parallel` with CUDA-aware MPI** can give slightly wrong forces that change from run to
  run in a box with a non-periodic direction (a slab, for example) when a subdomain is narrower
  than the pair cutoff plus the neighbor skin, so that LAMMPS exchanges ghost atoms in more than
  one swap per direction. Larger subdomains are not affected. The communication code involved
  comes from upstream SevenNet. Workarounds: `OFF_E3GNN_PARALLEL_CUDA_MPI=1` (communication
  through host buffers), or a neighbor skin small enough that the cutoff plus the skin fits in one
  subdomain.

## [SevenNet-Polar 0.3.4] - 2026-12-02
A performance release: faster Apple GPU kernels, larger systems on the Apple GPU as an option, and
faster force and virial sums in the multi-GPU LAMMPS pair style. Results agree with e3nn to
float32 rounding; the CUDA and FlashTP tensor-product code is not modified.

On an M5 Pro (PyTorch 2.14.1, ZrO2, 24 GB limit on process memory), against 0.3.3:
- ASE step (energy, forces, stress), the user guide's table (five models): 1.2-2.1x faster at 96
  atoms and 1.6-2.5x at 768 (the most for SevenNet-PM-M), 1.7-2.1x at 1,500 (the three models
  that fit there in both versions).
- Training, from a version benchmark of 27-28 Nov (SevenNet-PM-S and 7net-0): a step on 4 x 96
  atoms 1.5x faster with about 20% less memory kept for the backward pass; the largest
  single-structure batch grows from 1,500 to 2,592 atoms (SevenNet-PM-S) and from 2,592 to 4,116
  (7net-0).
- Largest force call: 7net-0 from 6,144 to 8,748 atoms (the other models unchanged); with
  `SEVENN_MPS_RADIAL_CHUNK=auto`, 20,736 (SevenNet-PM-S), 26,364 (7net-0), 12,000 (7net-l3i5),
  2,592 (7net-omni) and 1,500 (SevenNet-PM-M). One run per size; see the user guide.

### Added
- **Faster convolution kernels on the Apple GPU.** Three techniques described for LunaTP (Y. Zhou
  et al., arXiv:2610.18393), implemented for Metal in the generated source of
  `sevenn/mps/kernels.py` from the paper and from reading the published code for its method; no
  LunaTP code is included (see `THIRD_PARTY_NOTICES.md`):
  - path groups: a thread runs a group of paths with a bounded number of outputs per channel,
    where a convolution has many (`kernel_layout`);
  - the fused second order of force training: the backward of the first backward is one
    contraction kernel per output instead of several launches and PyTorch sums; `create_graph`
    still gives derivatives to any order through the first-order kernels;
  - the gradient of the edge filters is summed over channels inside a SIMD group (`simd_sum`),
    with a per-channel fallback where a probe finds another SIMD layout.
- **Radial networks on the Apple GPU.** The SiLU activations of the convolutions' radial
  networks run as one Metal kernel per derivative order up to the second, the orders that force
  training uses (`sevenn/mps/radial.py`), in eval and train mode; higher orders (derivatives of
  forces taken with `create_graph=True`) use PyTorch operations. Only their inputs are kept for
  the backward pass. `sevenn.mps.report(model)` counts them (`radial_fused`, `radial_e3nn`).
- **Radial matrix products with a Metal 4 matrix kernel.** Products with more than 32,768 rows
  (edges), where PyTorch's MPS matmul slows down, run a Metal 4 matrix kernel
  (`mpp::tensor_ops::matmul2d`, compiled at run time); the weight gradient is computed only when
  the backward pass uses it. A timing at first use keeps PyTorch's matmul on GPUs where the
  kernel is not faster, and it is skipped where Metal 4 is missing; `SEVENN_MPS_MATMUL=torch`
  turns it off (`mpp` forces it).
- **Edge lists ordered on the Apple GPU.** The destination and source orders of the edges, which
  every new graph needs (in MD, every step), are built on the GPU instead of on the CPU with
  NumPy; same orders, so results are unchanged.
- **Node layers for large inputs.** In eval mode, from 256 atoms on, a fused linear layer
  multiplies by its dense matrix, reading only the inputs it uses; the gate backward runs in
  parallel over its inputs. In train mode, node layers whose dense matrix would exceed 2 M
  entries (the large self-connections of SevenNet-PM-M) keep e3nn's block products; a
  self-connection over more than eight atom types keeps the fused per-type products.
- **Chunked radial weights for larger systems (opt-in, `SEVENN_MPS_RADIAL_CHUNK`).** The
  convolutions keep only the radial basis instead of the per-edge weights and run the radial network
  per chunk of edges, again in the backward pass (`sevenn/mps/chunked.py`). `on`: chunks of 32,769
  edges; a number: chunks of that many edges; `auto`: convolutions keep the usual path while the
  radial tensors they keep fit in a per-call budget, `SEVENN_MPS_RADIAL_KEEP` (default 0.1) times
  `torch.mps.recommended_max_memory()` (times `PYTORCH_MPS_HIGH_WATERMARK_RATIO` when set between 0
  and 1), and the others are chunked in chunks sized to `SEVENN_MPS_RADIAL_CHUNK_BUDGET` (default
  0.05 of the same memory). The budgets cover the radial tensors only and do not bound peak memory.
  Eval mode, first derivatives; off by default. The same scheme for NVIDIA GPUs, training included:
  LeChunk (https://github.com/AugustinLu/lechunk, doi:10.5281/zenodo.24716175).

### Changed
- **`pair_style e3gnn/parallel` sums forces and the virial where the model runs.** It copied dE/dr
  of every edge to the CPU and summed it there with PyTorch CPU operators (`repeat_interleave`,
  `scatter_reduce_`, `cat`; one thread in these runs). Forces now use `scatter_add_` with an
  expanded index and the virial is one FP64 product, -rᵀ·dE/dr, both on the model's device; only the
  per-atom forces and the 3x3 virial are copied back. Time per MD step against 0.3.3 (a
  SevenNet-Polar model with FlashTP, ZrO2, NPT, field along z; 20 steps, two alternating runs each):
  - GH200 (Miyabi-G), 49,152 atoms per GPU: 0.807 to 0.671 s on 1 GPU (-17%), 0.866 to 0.710 s
    on 8 GPUs (-18%); 2,592 atoms per GPU: -13% (1 GPU), -7% (8 GPUs);
  - A100 80 GB PCIe, 1 GPU: -15%, -22% and -13% at 2,592, 12,000 and 49,152 atoms;
  - RTX 4090: -11% to -14% from 2,592 to 15,972 atoms.

  Peak GPU memory is the same within 1 MiB. With the model on the CPU, a synthetic benchmark of the
  two sums alone (3.93 M edges, PyTorch 2.5.1) gives 2.4-3.2x less time than before at one thread on
  Xeon CPUs and 1.9x less on Grace; with all cores, 1.6-2.6x on the Xeons (16 to 32 cores) and 1.1x
  on Grace (72 cores). Forces agree with 0.3.3 to FP32 rounding (at most 1.2e-5 eV/Å); the virial is
  now summed in double instead of FP32, which moves the pressure by at most 3.2e-4 relative (0.23
  bar in any component).

### Fixed
- **Errors inside the logger on ranks other than 0** were suppressed (`Logger.__exit__` returned
  a true value); they now propagate.
- **Continued training, fine-tuning and appended modalities keep the checkpoint's layout.**
  `sevenn train` with `continue` (in the default mode, `train_v2`) and
  `sevenn cp --append_modal_yaml` built the new model from the input file's keys, so a dielectric-only checkpoint written before
  `_dielectric_l2` existed could not load its weights (a size mismatch), and a checkpoint trained
  with `_normalize_sph: False` was continued with the input's value (default `True`) without an
  error, so the continued model used another normalization of its spherical harmonics. Both keys now
  follow the checkpoint; a dielectric head added to a checkpoint that had none keeps its scalar-only
  last layer, and the log says that the head then predicts an isotropic tensor. Born charge and
  dielectric heads that need another last layer than the checkpoint's (dropping the head of an
  anisotropic dielectric model, or adding or dropping Born charges) now stop with an error that says
  so, instead of a size mismatch; appending a modality keeps the checkpoint's heads. A model built
  from a config without `_dielectric_l2` now records the key, so its checkpoint reloads.
- The dielectric-head fix and the corrected second-derivative error of the linear and gate kernels
  are listed under 0.3.3 (fixed after its release); the chunked radial weights' error, new here,
  likewise points to train mode.

## [SevenNet-Polar 0.3.3] - 2026-11-27
The Apple GPU code reorganized as upstream SevenNet asked for it (one subpackage, one entry point,
no flags), a bug fix in the higher derivatives of the Apple GPU convolution, and clearer
documentation of field MD and of the Apple GPU limits. The optimizations planned for 0.3.3 move to
0.3.4.

### Changed
- **The Apple GPU switch is the device.** Moving a model to `mps` (`model.to('mps')`, which
  `SevenNetCalculator`, `Trainer` and `sevenn inference` do) converts float64 parameters to float32,
  switches the e3nn layers to the fused kernels and pads edge lists; moving it away undoes it. All
  Apple GPU code is in `sevenn/mps/` (kernels, modules, padding, runtime, and the LAMMPS pair style
  in `sevenn/mps/lammps/`); the calculator, `Trainer` and `sevenn inference` contain none. A model
  instance given to the calculator on `device='mps'` is now changed in place (before, a copy was).
- **`device='auto'` selects the Apple GPU** on a Mac without CUDA (before: the CPU).
- **Opt-out: `SEVENN_DISABLE_MPS=1`** (also `true`, `yes`) keeps the reference e3nn code on the
  Apple GPU, and makes `device='auto'` select the CPU.
- **Removed:** `SEVENNET_MPS_OPT`, `mps_opt` and `mps_edge_bucket` of `SevenNetCalculator`,
  `--enable_mps` of `sevenn train`, `sevenn inference` and `sevenn patch_lammps`, and the modules
  `sevenn.lammps_pair` and `sevenn.lammps_external` (now `sevenn.mps.lammps.pair` and
  `.external`), `sevenn.nn.mps_opt` and `sevenn.nn.mps_fused` (now `sevenn.mps`) with the
  calculator's `mps_runtime` (`sevenn.mps.report(model)` counts the fused modules). Use the device
  and `SEVENN_DISABLE_MPS` instead. A LAMMPS built with 0.3 must be patched and built again.
- **`sevenn patch_lammps` detects the Apple GPU**: on a Mac with an Apple GPU that this PyTorch can
  run on, and no CUDA, it installs the Apple GPU pair style in place of the TorchScript ones (also
  for a CPU build; `SEVENN_DISABLE_MPS=1` keeps those). The plugin sources moved to
  `sevenn/mps/lammps/src/`.
- **Safeguards from the upstream pull request (MDIL-SNU/SevenNet#340):** 32-bit index checks in
  the linear and gate kernels; no kernel launch on an empty graph; a convolution whose generated
  shader does not compile keeps the e3nn code; no padding under autocast; the LAMMPS pair style
  refuses `neigh_modify include` and `pair_style hybrid`, returns at once with no local atoms, and
  checks every Python object it uses; `build_plugin.sh` says when libpython is missing; the
  `fix external` bridge checks the shapes of the calculator's results. A model built with
  cuEquivariance, FlashTP or OpenEquivariance is refused on the Apple GPU with an error.

### Fixed
- `sevenn get_model` wrote `chemical_symbols_to_index` in the key order of the type map, but the
  LAMMPS pair styles read a species' index from its position in that list: a checkpoint whose type
  map keys were out of index order was deployed with the wrong species and no error. Models
  deployed from such checkpoints must be deployed again (from upstream SevenNet #341).
- **Mixed higher derivatives through a non-contiguous convolution input on the Apple GPU.** The
  fused convolution saved the contiguous copies it made of its inputs. A copy made from a
  non-contiguous input (a transposed view, for example) is not connected to the caller's graph, so
  derivatives beyond the first through that input were missing (`None` where e3nn gives a value).
  The inputs are now saved as given; only the kernel launches read contiguous copies. SevenNet and
  SevenNet-Polar models pass contiguous inputs (checked for 7net-0 and SevenNet-PM-S), so energies,
  forces, stress, Born charges and force-loss training were not affected. A new test takes mixed
  derivatives to third order through transposed views and compares them with e3nn.
- The Python-version test workflow (from upstream SevenNet #339).

### Changed (documentation and outputs)
- **Outputs carry the real edges only**, in training, `sevenn inference` and the calculator: the
  pad edges are removed from every edge-shaped output. No current loss or metric reads edge
  tensors, so results are unchanged.
- **Field MD wording** (README, `FieldCalculator`): with a Direct model the field forces Z\*ᵀE are
  not the gradient of an energy, so a thermostat keeps a run stable but does not make it sample an
  equilibrium finite-field ensemble, and NPT sees only the zero-field stress. `enforce_asr` is for
  neutral cells: a charged cell has Σ_i Z\*_i = Q·I (also in the Born-charge tutorial).
- **Apple GPU limits documented** (`examples/apple_gpu/README.md`): eval-mode parameter gradients of
  the linear and self-connection layers, weights written through `param.data`, the 32-bit index
  limit (about 493,000 edges for SevenNet-PM-M), and the scope of the 0.3.2 padding (only the edge
  count is padded; memory was measured flat on fixed-size data sets). The training table and the
  example commands use the public SevenNet-PM-S and SevenNet-PM-M checkpoints.
- **Examples and tutorials follow the device switch:** the example scripts take `--kernels fused` or
  `--kernels e3nn` (was `--mps-opt fused|off`), and the tutorials' helper `T.calculator(model,
  device, kernels)`. The docs page, the examples and the tutorials give the same PyTorch versions
  (2.7 or later for the fused kernels; this release tested on 2.14 and 2.15).

### Fixed after the release (2026-11-30; version number unchanged)
- **Dielectric head without Born charges.** A model trained with `is_train_dielectric` but not
  `is_train_bec` kept only scalars in its last layer, so the anisotropic part of the predicted
  dielectric tensor had no input and was always zero. The last layer now keeps the l <= 2 even
  features for the dielectric head. Checkpoints written before keep their layout (model key
  `_dielectric_l2`, false when a checkpoint lacks it), so they load as before and still predict an
  isotropic tensor: retrain them to get the anisotropic part.
- **Second-derivative error of the Apple GPU linear and gate kernels** now points to train mode
  (`model.train()`), the only mode in which the force head keeps a graph to differentiate. It
  suggested `SEVENN_DISABLE_MPS=1`, which gives no second derivatives in eval mode.
- **Comments on the Born-charge convention** (`FieldCalculator`, LAMMPS pair styles) no longer name
  a file that is not in this package.
- **`AGENTS.md`**: notes for coding agents and people who run or change SevenNet-Polar.

## [SevenNet-Polar 0.3.2] - 2026-11-13
Bug fix for training and `sevenn inference` on the Apple GPU.

### Added
- **The log names the SevenNet-Polar release**: `version 0.12.2.dev0 (SevenNet-Polar 0.3.2)`.
  The package version stays the SevenNet one, which checkpoints record.

### Fixed
- **Memory growth in training and `sevenn inference` on the Apple GPU.** PyTorch's MPS backend
  compiles a graph for every new tensor shape and keeps it for the life of the process. Batches
  of a shuffled data set have a new number of edges almost every time, so a training run grew
  by about a gigabyte a minute: 19 GB and 20,000 cached graphs after six minutes for a small
  Polar model (32 channels, batches of 4 x 100 atoms). Batches are now padded to a multiple of
  256 edges, as the calculator already did for MD (`BatchPadder` in `sevenn/nn/mps_opt.py`):
  the same run stays at 5.8 GB with 787 graphs, at the same speed. Pad edges are never visited
  by the kernels, so energies, forces, stress, Born charges and gradients are unchanged (after
  one epoch the training metrics agree with the unpadded code to six digits); `sevenn
  inference` removes them again before writing results.
## [SevenNet-Polar 0.3.1] - 2026-11-12
Bug fix in the parallel LAMMPS pair style.

### Fixed
- **`pair_style e3gnn/parallel` on some processor grids.** Energies, forces and stress were wrong
  when the unsplit direction of the processor grid lies between two split ones (`2 1 2`, `2 1 3`,
  `3 1 2`, ...; LAMMPS chooses `2 1 2` by itself for 4 ranks on near-cubic boxes): up to 1.6e-2 eV/A
  in the forces of a 1,728-atom Si cell with 7net-0. Relay slots of the per-layer ghost exchange
  were keyed by atom index, so the copy of a relayed ghost made by the self-swap of the unsplit
  direction was forwarded with empty node features and its gradient was lost. They are now keyed by
  atom tag, like graph nodes, and the reverse exchange removes duplicates for all of them. All grids
  tested (`1 2 2`, `2 1 2`, `2 2 1`, `3 1 2` and the LAMMPS default) agree with one rank to float32
  noise. Present since the original SevenNet parallel pair style;
  with older builds, set a grid without that pattern, e.g. `processors 1 2 2`.

## [SevenNet-Polar 0.3] - 2026-11-11
Apple GPU support. Existing checkpoints run unchanged, and the CUDA, FlashTP and LAMMPS paths for
NVIDIA are not modified.

### Added
- **Citation.** `CITATION.cff` and a README entry for citing this version (Zenodo
  doi:10.5281/zenodo.24106383; all versions: doi:10.5281/zenodo.21334101).
- **Fused Metal kernels on Apple GPUs (`device='mps'`).** One generated Metal kernel per
  convolution gathers, contracts with the nonzero Clebsch-Gordan coefficients and scatters,
  without per-edge message tensors; three more give its first derivatives. Linear and
  self-connection layers share a sparse-matrix kernel, and the gate has its own. The coefficients
  are read off the e3nn modules, so results agree with e3nn to float32 noise. Modules switch class
  when the calculator is built (`sevenn/nn/mps_fused.py`, `sevenn/nn/mps_opt.py`); state dicts are
  unaffected. The model call is 17-31x faster than e3nn on the same GPU, and peak memory falls.
- **Calculator options.** `SevenNetCalculator(..., device='mps')` uses the kernels by default;
  `mps_opt='off'` gives the reference e3nn code on the GPU. `mps_edge_bucket` (default 256) pads
  the edge list with zero-weight edges so that MD keeps a few tensor shapes. `mps_runtime.report`
  lists what runs how. The kernels need `torch.mps.compile_shader`: all tests pass on 2.10-2.15;
  2.7-2.9 run checkpoints; 2.6 runs the e3nn code on the GPU with a warning. Before 2.6 the Apple
  GPU cannot run SevenNet at all (no `scatter_reduce` on MPS), and `device='mps'` stops with an error.
- **Command line.** `sevenn train input.yaml --enable_mps` and `sevenn inference --enable_mps`
  (`-mps`) run on the Apple GPU with the kernels, as `--enable_flash` does for FlashTP;
  `device: mps` in the YAML and `sevenn inference --device mps` do the same.
- **Ready for float64 shift and scale.** SevenNet 0.13.1 keeps the energy shift and scale in
  float64, which the Apple GPU does not have. They go to float32 when a model moves to MPS
  (`sevenn/nn/scale.py`); CPU and CUDA keep float64.
- **Training on the Apple GPU.** In train mode the convolution keeps its kernels: each derivative
  of the backward pass is one of the same three kernels with an input swapped, so force-loss
  training works to any order; linear, self-connection and gate layers run a few PyTorch
  operations. `Trainer` on `device='mps'` switches this on (`SEVENNET_MPS_OPT=off` keeps e3nn).
  A training step is 14-22x faster than e3nn with 4-7x less memory held for the backward pass.
- **Serial LAMMPS on a Mac.** `pair_style e3gnn` for Apple GPUs, built into LAMMPS with
  `sevenn patch_lammps --enable_mps` or as a plugin for `pip install lammps`
  (`sevenn/pair_e3gnn_mps/build_plugin.sh`); it embeds Python and calls the same calculator, as
  TorchScript cannot hold the kernels. One MPI rank and `units metal` only. A `fix external`
  bridge (`sevenn/lammps_pair.py`, `sevenn/lammps_external.py`) runs LAMMPS from Python.
- **Examples and tests.** `examples/apple_gpu/` (single point, MD, relaxation, memory planning,
  benchmark, LAMMPS) and `tests/unit_tests/test_mps_opt.py`, which compares every kernel and the
  whole model with e3nn and skips where no Apple GPU exists.
- **Tutorial notebooks.** `tutorials/` holds four notebooks that run on a laptop: a first
  calculation on the CPU, the Apple GPU and the fused kernels; molecular dynamics of silicon;
  relaxation and phonons; Born effective charges of ZrO2 and Li3PO4 with SevenNet-PM-S and
  SevenNet-PS-S. The models are downloaded once from Zenodo (doi:10.5281/zenodo.23734482) and
  checked. Without an Apple GPU the notebooks run on the CPU with smaller systems.

## [SevenNet-Polar 0.2] - 2026-10-29
Field forces change: re-examine field runs made with earlier versions (see "Fixed").

### Fixed
- **`pair_style e3gnn/parallel` aborted with CUDA-aware MPI and `-screen none`.** The
  communication device was set only on ranks with a screen or log file, so ranks > 0 kept it on
  the CPU and stopped in `index_select` ("Expected all tensors to be on the same device").
  It is now set on every rank. Results are unchanged where runs succeeded.
- **`pair_style e3gnn` could overflow its edge buffers.** They were sized at 1.2x the previous
  step's edge count, so a jump of more than 20% in one step (neighbour-list rebuilds at high
  temperature, a moving NPT cell) corrupted the stack and crashed later (segfaults seen at
  1700-1900 K). The buffers are now sized to the sum of the neighbour counts and allocated on
  the heap in both pair styles. Results are bit-identical when no overflow occurs.
- **LAMMPS field force was transposed** (`pair_style e3gnn` and `e3gnn/parallel`). The BEC
  convention is Z\*_ab = ∂P_a/∂r_b (field index first; model and DFT labels), so the force is
  F = Z\*ᵀE. The pair styles applied Z\*E, which gives wrong components transverse to the field
  whenever Z\* is non-symmetric (about 5–10% of the field force for ZrO₂ at 0.01–0.05 V/Å).
  Runs made under a field with earlier versions, NVT included, should be re-examined.
- **Batched dielectric readout divided by N+1.** `AtomReduce(reduce='mean')` counted the
  zero-initialised buffer as an extra element in batched mode (training, validation/test
  logging, `sevenn_inference`), so ε∞ was trained and logged as sum/(N+1) while ASE and LAMMPS
  used sum/N. Models trained with `is_train_dielectric` should be retrained if ε∞ is needed.
  Energy, force, stress and BEC readouts are unaffected.
- **FlashTP checkpoints could not be loaded without FlashTP** (CPU-only machines, or no
  `flashTP_e3nn`) when the backend was left to the checkpoint, as in `sevenn inference`,
  `model_from_checkpoint` and continued training: the model fell back to e3nn and the strict
  state-dict load failed on the e3nn convolution buffers (`output_mask`, w3j) that a FlashTP
  state dict does not have. The backend is now converted to e3nn, with a warning; predictions
  equal the FlashTP ones. Deploying a FlashTP model for LAMMPS without FlashTP now raises a clear
  `ImportError`. Passing `enable_flash=False` explicitly (e.g. the ASE calculator) already worked.
- **`sevenn inference` did not write the predicted BEC.** The `per_atom.csv` column held only
  "-", because the batched prediction was not split per structure. The predicted BEC is now
  written as Cartesian components (xx … zz, field index first, as the ASE calculator returns
  it), and `errors.txt` reports the diagonal and off-diagonal BEC RMSE when the model predicts
  BEC (unlabeled structures are skipped).

### Added
- `enforce_asr [yes|no]` after `efield` in `pair_coeff` (default **yes**): subtract the mean BEC
  so that Σ_i Z\*_i = 0 and the field forces sum to zero (no centre-of-mass drift). In the parallel
  pair style the mean is global over all MPI ranks.
- `sevenn.calculator.FieldCalculator`: the same field force and `enforce_asr` for ASE MD.
- `sevenn inference --enforce_asr` (`inference(..., enforce_asr=True)`), off by default: subtract the
  mean predicted BEC of each structure before the errors and `per_atom.csv` are written. Not for
  charged cells, where Σ_i Z\*_i = Q·I.
- The pair styles log the field settings.

### Documented
- There is no field energy or field stress for these models: the predicted Z\*(R) is not the
  Jacobian of a polarization function, so Z\*ᵀE is not the gradient of an energy. Reported
  energy and pressure are those of the zero-field model; NVE conservation checks and energy
  minimization under a field are not meaningful.

## [0.12.2.dev]
### Added
- Support OpenEquivariance

### Changed
- **[Breaking]** Rename optional dependency group `mliap` into `mliap12` (reflecting its CUDA 12.x dependency).
- Add `cueq13` and `mliap13` optional dependency groups for CUDA 13.x.

## [0.12.1]
### Fixed
- FlashTP with LAMMPS parallel in torch
- Single-atom inference failure with ASE+flashTP, LAMMPS-Torch and LAMMPS ML-IAP
- CI/CD bugs
- inconsistent argument namings of flashTP

### Changed
- ninja dependency added for FlashTP compile
- all CLI argument name of enabling flashTP is now 'enable_flash', not 'enable_flashTP'

### Added
- TorchSim interface and docs

## [0.12.0]
### Added
- Documentation moved to RTD
- LAMMPS-MLIAP integration with GhostExchangeOp

### Added
- SevenNet-Omni
- Example config for fine-tuning the SevenNet-MF-ompa model
- FlashTP support (https://github.com/SNU-ARC/flashTP)

### Changed
- ninja dependency added

### Fixed
- Multi modal model finetuning: Pass modal_map into config during multi-fidelity continual training #232
- omat deploy parallel fixed


## [0.11.2]
### Changed
- change cueq default config
- assign cell volume 0 instead of eps for non-pbc system
- remove redundant CELL and CELL_SHIFT

### Fixed
- Circular import in error_recorder


## [0.11.1]
From here, the version of 'main' branch has 'devX' after it diverges from the latest stable version

CLI interface changed in backward-compatible manner. Now `sevenn` has subcommands for
inference, train, etc

### Added
- subcommand with some aliases
- strict e3nn version requirement from __init__.py

### Changed
- pre-commit uses python3.11
- cuequivaraiance optional libraries
- some gitignores

### Fixed
- Circular import in sevenn.checkpoint (dev0)
- Fix typing issues
- Added missing typings (especially return type)


## [0.11.0]

Multi-fidelity learning implemented & New pretrained-models

### Added
- Build multi-fidelity model, SevenNet-MF, based on given modality in the yaml
- Modality support for sevenn_inference, sevenn_get_modal, and SevenNetCalculator
- sevenn_cp tool for checkpoint summary, input generation, multi-modal routines
- Modality append / assign using sevenn_cp
- Loss weighting for energy, force and stress for corresponding data label
- Ignore unlabelled data when calculating loss. (e.g. stress data for non-pbc structure)
- Dict style dataset input for multi-modal and data-weight
- (experimental) cuEquivariance support
- Downloading large checkpoints from url (7net-MF-ompa, 7net-omat)
- D3 wB97M param

### Changed
- Sort instructions of tensor product in convolution (+ fix flipped w3j coeff of old model)
- Lazy initialization for `IrrepsLinear` and `SelfConnection*`
- Checkpoint things using `sevenn/checkpoint.py`
- e3nn >= 0.5.0, to ensure changed CG coeff later on
- pandas as dependency
- old v1 presets are removed, liquid electrolyte fine-tune yaml is added

### Fixed
- More refactor for shift scale things + few bug fixes
- Correctly shuffle training set when distributed training is enabled
- D3 calculator system swap memory error fixed
- D3 compile uses $HOME/.cache if package directory is not writable


## [0.10.4]
### Added
- feats: D3 calculator
### Fixed
- bug: info dict sharing (therefore energy stress) when structure_list used
- torch >= 2.5.0 works
- numpy >= 2.0 works (need more testing)
### Changed
- sevennet_calculator.py => calculator
- fine tunine preset to use original loss function (Huber) and loss weights


## [0.10.3]
### Added
- SevenNet-l3i5, checkpoint, preset. (keywords: 7net-l3i5, sevennet-l3i5)
- SevenNet-l3i5 test
### Changed
- Now --help do not load unnecessary imports (fast!)
- README


## [0.10.2]
### Added
- Accelerated graph build routine if matscipy is installed  @hexagonerose
- matscipy vs. ase neighborlist unit test
- If valid set is not given but data_divide_ratio is given, validaset is created using random split. (shift, scale, and conv_denoiminator uses original whole statistics)
### Changed
- matscipy is included as dependency
- data_divide_ration defaults to 0.0 (not used)
### Fixed
- For torch version >= 2.4.0, Loading graph dataset no more raises warnings.
- Raise error when unknown element is found (SevenNetCalculator)

## [0.10.1]
### Added
- experimental `SevenNetAtomsDataset` which is memory efficient, can be enabled with `dataset_type='atoms'`
- Save meta data & statistics when the `SevenNetGraphDataset` saves its data.
### Changed
- Save checkpoint_0.pth (model before any training)
- `SevenNetGraphDataset._file_to_graph_list` -> `SevenNetGraphDataset.file_to_graph_list`
- Refactoring `SevenNetGraphDataset`, skips computing statistics if it is loaded, more detailed logging
- Prefer use .get when accessing config dict
### Fixed
- Fix error when loading `SevenNetGraphDataset` with other types of data (ex: extxyz) in one dataset


## [0.10.0]
SevenNet now have CI workflows using pytest and its coverage is 78%!
Substantial changes in cli apps and some outputs.

### Added
- [train_v2]: train_v2, with lots of refactoring + support `load_testset_path`. Original routine is accessible: `sevenn -m train_v1`.
- [train_v2]: `SevenNetGraphDataset` replaces old `AtomGrpahDataset`, which extends `InMemoryDataset` of PyG.
- [train_v2]: `sevenn_graph_build` for SevenNetGraphDataset. Previous .sevenn_data is accessible with --legacy option
- [train_v2]: Any number of additional datasets will be evaluated and recorded if it is given as 'load_{NAME}set_path' key (input.yaml).
- 'Univ' keyword for 'chemical_species'
- energy_key, force_key, stress_key options for `sevenn_graph_build`, @thangckt
- OpenMPI distributed training @thangckt
### Changed
- Read EFS of atoms from y_* keys of .info or .arrays dict, instead of caclculator results
- Now `type_map` and requires_grad is hidden inside `AtomGraphSequential`, and don't need to care about it.
- `log.sevenn` and `lc.csv` automatically find a safe filename (log0.sevenn, log1.sevenn, ...) to avoid overwriting.
- [train_v2]: train_v2 loads its training set via `load_trainset_path`, rather than previous `load_dataset_path`.
- [train_v2]: log.csv -> lc.csv, and columns have no units, (easier to postprocess with it) but still on `log.sevenn`.
### Fixed
- [e3gnn_serial]: can continue simulation even when atom tag becomes not consecutive (removing atom dynamically), @gasplant64
- [e3gnn_parallel]: undefined behavior when there is no atoms to send/recv (for non pbc system)
- [e3gnn_parallel]: incorrect force/stress in some edge cases (too small simulation cell & 2 process)
- [e3gnn_parallel]: revert commit 14851ef, now e3gnn_parallel is sane.
- [e3gnn_*]: += instead of = when saving virial stress and forces @gasplant64
- Now Logger correctly closes a file.
- ... and lots of small bugs I found during writing `pytest`.

## [0.9.5]
### Note
This version is not stable, but I tag it as v0.9.5 before making further changes.
LAMMPS `pair_e3gnn_parallel.*` should be re-compiled for the below changes regarding LAMMPS parallel.
This is the first changelog and may not reflect all the changes.
### Added
- Stress compute for LAMMPS sevennet parallel
- `sevenn_inference` now takes .extxyz input
- `sevenn_inference` gives MAE error
- Experimental `sevenn_inference` on the fly graph build option
### Changed
- **[Breaking]** Parallel LAMMPS model changed, old deployed parallel models will not work
- **[Breaking]** Parallel LAMMPS takes the directory of potentials as input. Accordingly, `sevenn_get_model -p` creates a folder with potentials.
- **[Breaking]** Except for serial LAMMPS models, force and stress are computed from gradients of edge vectors, not positions.
- Separate interaction block from model build
- Add typing for most of functions
- Remove clang pre-commit hook as it breaks lammps pair files
- `torch.load` with `weights_only=False`
- Line length limit 80 -> 85
- Refactor
### Fixed
- Correct batch size for SevenNet-0(11July2024)

## [0.9.4] - 2024-08-26
### Added
- D3 correction (contributed from dambi3613) for LAMMPS serial
