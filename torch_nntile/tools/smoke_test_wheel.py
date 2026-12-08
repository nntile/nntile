# @copyright (c) 2022-present Skolkovo Institute of Science and Technology
#                              (Skoltech), Russia. All rights reserved.
#                 2023-2026    Artificial Intelligence Research Institute
#                              (AIRI), Russia. All rights reserved.
#
# NNTile is software framework for fast training of big neural networks on
# distributed-memory heterogeneous systems with GPU acceleration.
#
# @file torch_nntile/tools/smoke_test_wheel.py
# NNTile 2.0 file.
#
# @version 2.0.0

import os

import torch

import torch_nntile
from torch_nntile import _C
from torch_nntile.nn import functional, module
from torch_nntile.nn.model import DeepReLU

# Wheel smoke compiles a tiny graph; opt in to the public compiler.
os.environ.setdefault("NNTILE_ENABLE_LOCAL_COMPILER", "1")

# The build-info flag must agree with the loaded extension.
_ = torch_nntile.built_with_cuda()
if bool(_C.built_with_cuda()) != bool(torch_nntile.built_with_cuda()):
    raise SystemExit(
        "built_with_cuda mismatch between _build_info and _C "
        f"(py={torch_nntile.built_with_cuda()} native={_C.built_with_cuda()})"
    )

if not hasattr(functional, "relu") or not hasattr(module, "Linear"):
    raise SystemExit("expected torch_nntile.nn.functional and nn.module")
if DeepReLU is not torch_nntile.nn.model.DeepReLU:
    raise SystemExit("expected torch_nntile.nn.model.DeepReLU")

print(
    f"torch_nntile smoke: backend={torch_nntile.backend()} "
    f"BUILT_WITH_CUDA={torch_nntile.built_with_cuda()}"
)

# Two wheels from one source. The CUDA wheel runs the classic
# torch_nntile.nn ops on one device, and a wheel-build runner without a
# GPU verifies the artifact and skips compute. The simulation wheel has
# no device kind at all: it plans and times the same ops, so its smoke
# run is a simulated one and needs no GPU.
if not torch_nntile.built_with_cuda():
    torch_nntile.init_context(
        ncuda=1, verbose=0, cpu_fallback=False, simulate=True
    )
    with torch.no_grad():
        x = torch.tensor([-1.0, 2.0, -3.0], dtype=torch.float32).to("nntile")
    out = functional.relu(x)
    del out
    torch_nntile.compile_graph()
    torch_nntile.run()
    torch_nntile.wait()
    if not torch_nntile.is_simulated():
        raise SystemExit(
            "torch_nntile smoke: the simulation wheel did not start a "
            "simulated runtime"
        )
    result = torch_nntile.simulation_result()
    if not result["has_plans"]:
        raise SystemExit("torch_nntile smoke: the simulated run planned nothing")
    torch_nntile.shutdown_context()
    print(
        "torch_nntile smoke: simulated relu OK "
        f"({len(result['plans'])} plans, {len(result['trace'])} timed ops)"
    )
    raise SystemExit(0)

if not torch.cuda.is_available():
    print("torch_nntile smoke: no CUDA device; skipping compute leg")
    raise SystemExit(0)

torch_nntile.init_context(ncuda=1, verbose=0, cpu_fallback=False)
with torch.no_grad():
    x = torch.tensor([-1.0, 2.0, -3.0], dtype=torch.float32).to("nntile")
out = functional.relu(x)
torch_nntile.compile_graph()
torch_nntile.run()
with torch.no_grad():
    result = out.cpu()
torch.testing.assert_close(
    result,
    torch.tensor([0.0, 2.0, 0.0], dtype=torch.float32),
)
print("torch_nntile smoke: NNHaul classic relu OK")
