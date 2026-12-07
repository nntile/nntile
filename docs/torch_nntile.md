<!--
 @copyright (c) 2022-present Skolkovo Institute of Science and Technology
                              (Skoltech), Russia. All rights reserved.
                2023-2026    Artificial Intelligence Research Institute
                              (AIRI), Russia. All rights reserved.

 NNTile is software framework for fast training of big neural networks on
 distributed-memory heterogeneous systems with GPU acceleration.

 @file docs/torch_nntile.md
 @version 2.0.0
-->

# torch_nntile (NNTile 2.0)

PyTorch **PrivateUse1** backend registered as `device="nntile"`, backed by
**PyTorch autograd**. Builds link **libnntile**, which runs on **NNHaul** with
chunk-addressable kernels on one CUDA GPU.

Two wheels come from the one source. The CUDA wheel, `torch_nntile-2.0.0`,
runs on a GPU. The simulation wheel, `torch_nntile-2.0.0+sim`, is built
without CUDA against CPU-only torch: the same Python surface, recording
and compiling the same graphs, over a runtime that plans and times them
and executes nothing. `torch_nntile.built_with_cuda()` tells which one is
installed.

NNTile 2.0 has one Python surface:

- `torch_nntile.nn` — classic NNTile kernels and models:
  - `torch_nntile.nn.functional` — autograd functions (`gemm`, `sdpa_*`,
    `cross_entropy`, `layer_norm`, `rope`, …)
  - `torch_nntile.nn.module` — `torch.nn.Module` subclasses
  - `torch_nntile.nn.model` — full models (`GPT2LMHead`, `Llama`, `BERT`, …)

Stock `torch.nn` / `torch.nn.functional` on `device="nntile"` is **not
supported**: NNTile 2.0 has one torch_nntile stack, the classic kernels.
No wheel executes on a CPU (the simulation wheel installs on one and
simulates), macOS is gone, and flash SDPA is gone.

## Build

```bash
TORCH_PREFIX=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')
cmake --preset nnhaul -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build --preset nnhaul -j
```

This build needs CUDA, cuBLAS and LibTorch. It produces
`libnntile.so`, `libnnhaul.so`, `libtorch_nntile.so`, and a local
`torch_nntile` wheel under `build-nnhaul/wheelhouse`. The simulation wheel
is the same tree with `NNTILE_ENABLE_CUDA=OFF` against CPU-only LibTorch
([build/README.md](build/README.md#simulation-wheel-no-cuda-toolkit)).

## Train a model

```python
import os
os.environ["NNTILE_ENABLE_LOCAL_COMPILER"] = "1"

import torch
import torch_nntile

torch_nntile.init_context(ncuda=1)
x = torch.randn(4, 8).to("nntile")
w = torch.randn(8, 16).to("nntile")
y = torch_nntile.nn.functional.gemm(x, w, ndim=1)
torch_nntile.compile_graph()
torch_nntile.run()
torch_nntile.wait()
```

The classic GPT-2 training example is
[`torch_nntile/examples/train_gpt2.py`](../torch_nntile/examples/train_gpt2.py).

## Simulate a model

The same program with a simulated context plans and times every graph from
a cost profile and computes nothing:

```python
os.environ["NNTILE_ENABLE_LOCAL_COMPILER"] = "1"
os.environ["NNHAUL_PROFILE_PATH"] = "gpu.profile"   # a cost profile of a real run
torch_nntile.init_context(ncuda=1, simulate=True)
# ... the same recording, compile_graph(), run() and wait() ...
estimate = torch_nntile.simulation_result()   # run_makespan, plans, trace
```

A cost profile comes from a real run of the same program: `NNHAUL_PROFILE_PATH`
on a real run saves one at that path when the run ends, and the GPU gate
publishes the one of its GPT-2 workload
([simulation.md](../nnhaul/docs/simulation.md)). A path that names no file
starts an empty profile: every act is then priced at zero, and the
estimate's `run_makespan_rmse` says so with an infinity.

`torch_nntile/examples/train_gpt2.py train`, with the real run's arguments
and `--simulate --simulation-report PATH`, does this for the GPT-2 example
and writes a JSON report: the plan
count, the op counts by kind and by lane, the acts the profile has no entry
for, the makespan and its rmse. See [graph.md](graph.md#simulation).

## Migration from 1.x

NNTile 1.x stock-`torch.nn`/HF-on-`nntile`, CPU, macOS, and flash-SDPA
paths are not available in 2.0. Stay at the `1.1.0` tag for those products.
