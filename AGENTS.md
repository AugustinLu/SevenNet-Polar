# AGENTS.md

Notes for coding agents, and for people, who run or change SevenNet-Polar. The user guides in
`docs/source/user_guide/` and `CHANGELOG.md` are the reference; this page lists what is easy to get wrong and
points to them.

## What this package is

A fork of [SevenNet](https://github.com/MDIL-SNU/SevenNet) that adds Born effective charges (Z\*) and a
dielectric tensor as model outputs, the force of an electric field in ASE and LAMMPS, and fused kernels for
Apple GPUs. `pyproject.toml` carries the version of the SevenNet base; the SevenNet-Polar releases are the
sections of `CHANGELOG.md`.

## Install, then check which copy runs

```bash
python -m pip install -e ".[test]"
(cd ~ && python -c "import sevenn; print(sevenn.__file__)")
```

The path printed must be this checkout. Run the check from outside the checkout: inside it, Python imports
`./sevenn` whatever is installed, while `pytest` and the `sevenn` command can still run another installed copy
(upstream SevenNet, or another checkout) without any error.

## Running a model

- ASE: `SevenNetCalculator(model, device=...)` (`sevenn/calculator.py`). Besides energy, forces and stress it
  returns `born_effective_charges` (one 3×3 tensor per atom) and `dielectric_tensor` when the model was
  trained for them: `is_train_bec` (see `README.md`) and `is_train_dielectric` with `dielectric_loss_weight`
  (not yet in the guides: see `sevenn/model_build.py` and `sevenn/train/loss.py`).
- The pretrained checkpoints (`docs/source/user_guide/pretrained.md`) are SevenNet potentials without
  Born-charge or dielectric heads. Some (omat, omni, MF-ompa, ...) are downloaded from GitHub on first use,
  tens of MB or more each (7net-omni: 103 MB): ask the user before a first use, or point to a local file.
- Training labels: Born charges per atom in `atoms.arrays['born_effective_charges']` (N×3×3, or N×9 row by
  row; another name with `bec_key`), field index first, as below; nothing checks the order. The dielectric
  tensor goes in `atoms.info['dielectric_tensor']`. A missing Born-charge label becomes NaN and is masked out
  of the loss, without an error.
- A checkpoint trained for the dielectric tensor without `is_train_bec` and written before the
  `_dielectric_l2` model key existed predicts an isotropic tensor (its last layer kept only scalars); it loads
  as before, and retraining gives the anisotropic part.
- Electric field from ASE: `FieldCalculator(base_calculator, enforce_asr=True)` and `set_efield(E)` in V/Å.
  From LAMMPS: the `efield` keyword of `pair_coeff` (`README.md`). Both need a model trained with
  `is_train_bec`. `FieldCalculator` raises without Born charges, but the TorchScript LAMMPS pair styles then
  apply no field force and give no error: check that forces change under a field.
- Convention: `Z*[i, a, b] = dP_a / dr_{i,b}`, first index = field direction; the field force is `F_{i,b} =
  sum_a Z*_{i,ab} E_a` (Z\*ᵀE). Pair styles before 2026-09 used the transpose.
- The field force derives from no energy: no field energy, no field stress. Under a field, energy minimization
  and NVE energy-conservation checks are not meaningful, NPT sees only the zero-field stress, and MD is
  field-driven dynamics, not an equilibrium finite-field ensemble.
- `enforce_asr` makes the charges sum to zero, right for neutral cells only.
- Second derivatives (Hessians by autograd) need the model in train mode: in eval mode the force head frees
  its graph, on every device, and the calculator gives first derivatives only. Call `model.train()` and
  differentiate the predicted energy. On the Apple GPU the fused kernels of eval mode also raise an error
  under `create_graph`, and the default radial tables add up to about 1e-3 eV/Å² to a Hessian: build the
  calculator with `radial_table=False` for Hessians (`docs/source/user_guide/mps.md`, Radial tables).

## Devices

- In Python (calculator, `sevenn inference`): `device='cuda'`, `'cpu'`, `'mps'` (Apple GPU) or `'auto'`. A
  training YAML takes `cpu`, `cuda` or `mps` under `train`, not `auto`; without `device` it trains on CUDA or
  the CPU, never on the Apple GPU.
- Apple GPU (`docs/source/user_guide/mps.md`): float32 only, so results agree with the CPU to float32
  precision, not bit for bit. `SEVENN_DISABLE_MPS=1` with `device='mps'` keeps the reference e3nn code on the
  GPU, for cross-checks; with `device='auto'` it selects the CPU instead. `PYTORCH_ENABLE_MPS_FALLBACK=1` lets
  PyTorch run operations on the CPU silently; leave it unset when measuring speed.
- Radial tables are on by default for a calculator built from a checkpoint on the Apple GPU (forces measured
  within about 1e-5 eV/Å of the exact networks). `radial_table=False` or `SEVENN_MPS_RADIAL_TABLE=off` keeps
  the exact networks. The tables rewrite `calc.model`: build the calculator with `radial_table=False` before
  saving that model or training from it.
- `SEVENN_MPS_RADIAL_CHUNK=on` or `=auto` (eval mode only) trades speed for memory in large systems. A number
  is a chunk size in edges, so `=1` is not "on". It applies only to convolutions without a radial table; with
  the default tables it changes nothing.
- GPU memory on a Mac is the system's memory: a large system can make the whole machine swap. Grow sizes step
  by step, and cap PyTorch with `PYTORCH_MPS_HIGH_WATERMARK_RATIO` (with a low watermark below it), set before
  importing torch and never 0: see `examples/apple_gpu/_common.py`.
- LAMMPS on a Mac: a serial pair style that loads the checkpoint itself (no `sevenn get_model`).

## Changing the code

- Where things are: `sevenn/model_build.py` (model assembly, polar heads), `sevenn/nn/` (layers),
  `sevenn/train/`, `sevenn/calculator.py`, `sevenn/pair_e3gnn/` (LAMMPS, C++ and CUDA), `sevenn/mps/` (Apple
  GPU code: kernel generation, fused modules, edge padding, radial networks, chunked radial weights, radial
  tables, the Mac LAMMPS pair style).
- The Apple GPU path is switched on by `model.to('mps')` and off by moving the model away. Keep kernels,
  padding and tables in `sevenn/mps/`; outside it there are only small hooks (`sevenn.util.auto_device`,
  `AtomGraphSequential._apply`, the route in `sevenn patch_lammps`, and the calculator's table setup). Add no
  more.
- Tests: `pytest tests/unit_tests`. On a fresh checkout `tests/unit_tests/test_pretrained.py` downloads five
  checkpoints, about 710 MB: ask first, or add `--ignore=tests/unit_tests/test_pretrained.py`. Apple GPU tests
  skip where there is no Apple GPU, and CUDA-only tests skip without CUDA: a skip is not a pass, so run
  changes to `sevenn/mps/` on a Mac; the Mac LAMMPS tests also need LAMMPS's Python module or the plugin.
  `tests/lammps_tests` need a LAMMPS build.
- Style: `pre-commit run --files <changed files>` (flake8 with 85 columns, isort, single quotes, codespell;
  config in `.pre-commit-config.yaml` and `setup.cfg`). `pre-commit` is not in the `[test]` extra, and the
  config asks for Python 3.12.
- A change to numerics is checked against the reference path (CPU, or `SEVENN_DISABLE_MPS=1` with
  `device='mps'`) for energies, forces, stress and Z\*. A speed claim needs separate processes run in
  alternation, medians, the machine and the PyTorch version; one run is not a measurement.
- Behaviour changes go into `CHANGELOG.md` and the user guide in the same commit.
