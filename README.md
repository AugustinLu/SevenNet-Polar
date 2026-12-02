# SevenNet-Polar

SevenNet-Polar is based on the original [SevenNet](https://github.com/sevennet-dev/sevennet) package, a graph neural network (GNN)-based interatomic potential package.

This package extends SevenNet by adding support for Born Effective Charge (BEC) fitting. Additionally, it features an [Atomic Simulation Environment (ASE)](https://wiki.fysik.dtu.dk/ase/) calculator and a LAMMPS interface; the LAMMPS interface supports multi-GPU execution.

For general information on the base SevenNet package, please refer to the [SevenNet documentation](https://sevennet.readthedocs.io/en/latest/).

## Features
 - Born Effective Charge (BEC) fitting
 - [Atomic Simulation Environment (ASE)](https://wiki.fysik.dtu.dk/ase/) calculator (python), on one device (CPU, CUDA or Apple GPU)
 - GPU-parallelized molecular dynamics with LAMMPS, featuring multi-GPU support
 - Pretrained GNN interatomic potential and fine-tuning interface
 - CUDA-accelerated D3 (van der Waals) dispersion
 - Multi-fidelity training for combining multiple databases with different calculation settings
 - [Tensor product accelerators](https://sevennet.readthedocs.io/en/latest/user_guide/accelerator.html)

## Installation and user guides

Installation (including LAMMPS and D3) and user guides for the base package can be found in the [SevenNet documentation](https://sevennet.readthedocs.io/en/latest/). SevenNet-Polar installs from this repository, after PyTorch for your machine:

```bash
git clone https://github.com/AugustinLu/SevenNet-Polar.git
pip install ./SevenNet-Polar
```

On a Mac with Apple silicon, the Apple GPU (`device='mps'`) runs fused Metal kernels: see [docs/source/user_guide/mps.md](docs/source/user_guide/mps.md), the examples in [examples/apple_gpu](examples/apple_gpu/) and the [tutorials](tutorials/). Its LAMMPS pair style loads the checkpoint (`.pth`) itself, without `sevenn get_model`.

The old README (prior to v0.12.0) can be found [here](./docs/old_readme/).


## Training and Using SevenNet-Polar

SevenNet-Polar introduces new configurations to train models that predict Born Effective Charges (BEC). These options are additions to the regular SevenNet training configuration.

### Training Configuration

To enable BEC training, use `is_train_bec: True` and set the `bec_loss_weight`. The validation metrics for BEC can be tracked using `['BornEffectiveCharges', 'DiagRMSE']` and `['BornEffectiveCharges', 'OffDiagRMSE']` in the `error_record`.

**Single-task (BEC only) training example:**

```yaml
model:
  chemical_species: 'auto'
  cutoff: 6.0
  channel: 64
  lmax: 3
  num_convolution_layer: 4

train:
  random_seed: 1
  num_workers: 4
  epoch: 500
  is_train_stress: False
  is_train_bec: True
  loss: 'mse'
  optimizer: 'adam'
  optim_param:
      lr: 0.005
  scheduler: 'exponentiallr'
  scheduler_param:
      gamma: 0.992
  energy_loss_weight: 0.0
  force_loss_weight: 0.0
  bec_loss_weight: 10.0
  stress_loss_weight: 0.0
  per_epoch: 10
  error_record:
    - ['Energy', 'RMSE']
    - ['Force', 'RMSE']
    - ['Stress', 'RMSE']
    - ['BornEffectiveCharges', 'DiagRMSE']
    - ['BornEffectiveCharges', 'OffDiagRMSE']
    - ['TotalLoss', 'None']

data:
  batch_size: 4
  shift: 'per_atom_energy_mean'
  scale: 1.0
  data_format: 'ase'
  data_format_args:
    format: 'extxyz'
    index: '::'

  load_trainset_path: ['train.xyz']
  load_validset_path: ['val.xyz']
  load_testset_path:  ['test.xyz']
```

**Multi-task (Energy, Forces, Stress, and BEC) training example:**

```yaml
model:
  chemical_species: 'auto'
  cutoff: 6.0
  channel: 64
  lmax: 3
  num_convolution_layer: 4

train:
  random_seed: 1
  num_workers: 4
  epoch: 500
  is_train_stress: True
  is_train_bec: True
  loss: 'mse'
  optimizer: 'adam'
  optim_param:
      lr: 0.005
  scheduler: 'exponentiallr'
  scheduler_param:
      gamma: 0.992
  energy_loss_weight: 1.0
  force_loss_weight: 0.1
  bec_loss_weight: 10.0
  stress_loss_weight: 1.0e-6
  per_epoch: 10
  error_record:
    - ['Energy', 'RMSE']
    - ['Force', 'RMSE']
    - ['Stress', 'RMSE']
    - ['BornEffectiveCharges', 'DiagRMSE']
    - ['BornEffectiveCharges', 'OffDiagRMSE']
    - ['TotalLoss', 'None']

data:
  batch_size: 4
  shift: 'per_atom_energy_mean'
  scale: 1.0
  data_format: 'ase'
  data_format_args:
    format: 'extxyz'
    index: '::'

  load_trainset_path: ['train.xyz']
  load_validset_path: ['val.xyz']
  load_testset_path:  ['test.xyz']
```

### LAMMPS Interface with Electric Field

The LAMMPS interface supports applying an external electric field directly through the `pair_coeff` command by adding the `efield` keyword followed by the field vector components (in V/Å). Each atom receives the force F_b = Σ_a Z\*_ab E_a, where the first index of the Born effective charge tensor is the field direction (Z\*_ab = ∂P_a/∂r_b).

> **Note (2026-09):** earlier versions of the pair styles used the rows of Z\* where the force uses its columns (F_b = Σ_a Z\*_ba E_a, the transposed product). For non-symmetric Z\* this gives wrong force components transverse to the field (about 10% of the field force for ZrO2 at 0.05 V/Å). Runs made with those versions, NVT included, should be re-examined wherever transverse forces matter.

**Serial Calculation:**

```lammps
pair_style     e3gnn
# Apply an electric field of 0.01 in the z-direction
pair_coeff     * * model.pt efield 0.0 0.0 0.01 Zr O
```

**Parallel GPU Calculation:**

```lammps
# Use parallel pair_style
pair_style     e3gnn/parallel
# Apply an electric field of 0.01 in the z-direction (requires specifying the number of message-passing layers, e.g., 4)
pair_coeff     * * 4 deployed_parallel_model_dir efield 0.0 0.0 0.01 Zr O
```

Optional keywords may follow the field vector, in any order:

| keyword | default | meaning |
|---|---|---|
| `enforce_asr [yes\|no]` | `yes` | Project out the mean BEC so that Σ_i Z\*_i = 0 before it is used: the field forces then sum to zero (no centre-of-mass drift). A bare `enforce_asr` means `yes`. For neutral cells only: a charged cell has Σ_i Z\*_i = Q·I. |

```lammps
pair_coeff     * * model.pt efield 0.0 0.0 0.01 enforce_asr yes Zr O
```

**No field energy, no field stress.** The BEC is predicted per atom and is not the Jacobian of any polarization function, so the field force Z\*ᵀE is not the gradient of an energy. There is therefore no field energy and no field virial: the reported energy and pressure are those of the zero-field model, and `fix npt` under a field sees only the zero-field stress (as with LAMMPS's own `fix efield` by default). MD under a field is therefore driven by non-conservative forces: a thermostat keeps it stable, but it does not sample an equilibrium finite-field ensemble, and NPT sees only the zero-field stress; describe such runs as field-driven dynamics. NVE energy-conservation checks and energy minimization under a field are not meaningful. `enforce_asr yes` is for neutral cells: a charged cell has Σ_i Z\*_i = Q·I, so leave it off there.

The same field force and `enforce_asr` are available from ASE via `sevenn.calculator.FieldCalculator`, for users who prefer to drive MD from ASE rather than LAMMPS.

For batch evaluation, `sevenn inference` writes the raw predicted BEC by default. Add `--enforce_asr` to subtract the mean predicted BEC of each structure before the errors and `per_atom.csv` are written (Σ_i Z\*_i = 0 for every structure). Leave it off for charged cells, where Σ_i Z\*_i = Q·I.

## Citation

If you use SevenNet-Polar, please cite our [preprint](https://arxiv.org/abs/2607.14827):

```bib
@article{lu_sevennet_polar_2026,
	title = {SevenNet-Polar for MultiTask Prediction of Energy, Forces, Stress, and Born Effective Charges: Development and Application to ZrO2, Li3PO4, and Perovskites},
	journal = {arXiv preprint},
	doi = {10.48550/arXiv.2607.14827},
	author = {Lu, Anh Khoa Augustin and Arai, Shungo and Park, Yutack and Han, Seungwu and Miyazaki, Tsuyoshi and Watanabe, Satoshi},
	year = {2026},
}
```

If you use the Apple GPU kernels (`device='mps'`), please also cite the code. The record of 0.3, which introduced them, is below ([Zenodo](https://doi.org/10.5281/zenodo.24106383)); the DOI of each later version is listed under the all-versions DOI given after it:

```bib
@software{lu_sevennet_polar_0_3_2026,
	title = {SevenNet-Polar 0.3: fused Metal kernels for SevenNet on Apple GPUs},
	version = {0.3},
	publisher = {Zenodo},
	doi = {10.5281/zenodo.24106383},
	author = {Lu, Anh Khoa Augustin and Arai, Shungo and Park, Yutack and Han, Seungwu and Miyazaki, Tsuyoshi and Watanabe, Satoshi},
	year = {2026},
}
```

The chunked radial weights of the Apple GPU path (`SEVENN_MPS_RADIAL_CHUNK`) use the scheme of LeChunk, which runs the radial networks of SevenNet chunk by chunk on NVIDIA GPUs, training included ([GitHub](https://github.com/AugustinLu/lechunk), [Zenodo](https://doi.org/10.5281/zenodo.24716175)). If you use them, please also cite:

```bib
@software{lu_lechunk_2026,
	title = {LeChunk: exact chunked radial networks for SevenNet},
	version = {0.1.0},
	publisher = {Zenodo},
	doi = {10.5281/zenodo.24716175},
	url = {https://github.com/AugustinLu/lechunk},
	author = {Lu, Anh Khoa Augustin},
	year = {2026},
}
```

To cite the code without a specific version, use the DOI that covers all versions: [10.5281/zenodo.21334101](https://doi.org/10.5281/zenodo.21334101). `CITATION.cff` gives the same information to GitHub's "Cite this repository".

If you use the base SevenNet code, please cite the original [paper](https://pubs.acs.org/doi/full/10.1021/acs.jctc.4c00190):

```bib
@article{park_scalable_2024,
	title = {Scalable Parallel Algorithm for Graph Neural Network Interatomic Potentials in Molecular Dynamics Simulations},
	volume = {20},
	doi = {10.1021/acs.jctc.4c00190},
	number = {11},
	journal = {J. Chem. Theory Comput.},
	author = {Park, Yutack and Kim, Jaesun and Hwang, Seungwoo and Han, Seungwu},
	year = {2024},
	pages = {4857--4868},
}
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

SevenNet-Polar is a fork of the original SevenNet package, which is also licensed under the MIT License by Yutack Park. The original license is preserved in the [LICENSE.SevenNet](LICENSE.SevenNet) file.
