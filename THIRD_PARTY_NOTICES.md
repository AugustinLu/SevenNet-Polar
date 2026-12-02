# Third-party notices

SevenNet-Polar is licensed under the MIT License ([LICENSE](LICENSE)); the original SevenNet license is kept in
[LICENSE.SevenNet](LICENSE.SevenNet). This file credits outside work whose ideas the code follows.

## LunaTP

The Apple GPU kernels in `sevenn/mps/kernels.py` use three techniques described for LunaTP:

- **path groups** (path-group parallelism): a GPU thread computes a group of tensor-product paths with a bounded
  number of outputs, instead of every path of a convolution (`kernel_layout`, `path_groups`, `x_groups`);
- **fused derivative branches** (multi-level reuse): in force training, the backward of the first backward computes
  each output in one kernel that sums its branches and reads the shared inputs once (`generate_msl` with
  `tangents`, `_UvuB`, `_uvu_second`);
- **reduction of the edge-filter gradient over channels inside a SIMD group** (a warp-shuffle reduction in LunaTP,
  `simd_sum` here).

Source: Y. Zhou, M. Li, C. Wang, X. Zhang, G. Tan, W. Jia, *LunaTP: Enabling Efficient and Scalable Tensor Product
for Equivariant MLIPs*, arXiv:2610.18393 (2026), https://arxiv.org/abs/2610.18393.

LunaTP's implementation is LunaEquivariance (https://github.com/HPC-AI-Team/LunaEquivariance), Copyright (c) 2026,
HPC-AI-Team, distributed under the BSD 3-Clause License. **No source code from LunaEquivariance is included in
SevenNet-Polar**: the Metal kernels and their generator were written independently for Apple GPUs, from the paper
and from reading the published code for its method. The rest of the Apple GPU backend (node-centric kernels without
atomics, nonzero Clebsch-Gordan coefficients probed from e3nn, derivatives to any order from three kernels, the
linear, self-connection and gate kernels) predates this and does not derive from LunaTP.

The names of LunaTP, LunaEquivariance, HPC-AI-Team and their authors are used here only to credit the source of
these ideas; they do not endorse SevenNet-Polar. If you redistribute LunaEquivariance itself, its BSD 3-Clause terms
apply to it.
