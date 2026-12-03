# GPU-SLS Acceleration: JAX Reference Baseline

## Research objective

Develop a coordinated native CUDA implementation of GPU-SLS,
with the objective of reducing end-to-end robust MPC solve
latency and memory overhead while preserving numerical
correctness, convergence and constraint satisfaction.

A separate native CPU C++ implementation is no longer an
intermediate project milestone.

The proposed architecture consolidates solver operations into
a fused or persistent CUDA kernel where practical, reducing
kernel launches and intermediate memory traffic. A single
kernel is an architectural hypothesis to evaluate, not a
requirement that overrides measured performance.

## Reference implementation

Repository: https://github.com/ivoleti18/gpu_sls_acceleration
Reference branch: benchmark/rti-v1

Implementation history:
- 7de8217: RTI benchmarking and convergence diagnostics.
- 89353ae: Warmed core timing and compilation measurements.
- d7e7f54: Component isolation and reusable fixtures.
- 55d70f6: ADMM replay verification and diagnostic fixtures.

Pinned iLQR submodule:
273d78dec439ed270af6f9cb8340af801fefd332

The reference branch is to remain separate from experimental
CUDA development.

## Benchmark environment

- NVIDIA GeForce RTX 3060 Laptop GPU, 6 GB VRAM
- NVIDIA driver 535.183.01
- Python 3.11.18
- JAX and JAXlib 0.8.1
- Float32 reference calculations
- CUDA toolkit 12.6.68
- GCC/G++ 11.4.0
- CMake 3.22.1

The native CUDA environment should be verified with a compiled
GPU smoke test before development.

## Benchmark phases

Phase 1:
Measure full MPC updates, solver convergence and physical
trajectory diagnostics.

Phase 2:
Separate warmed solver execution from JAX compilation and
investigate wrapper overhead.

Phase 3:
Capture identical component workloads, compare isolated
execution against integrated execution, and export reusable
input/output fixtures.

See ../../README.md for detailed benchmark methodology.

## Results

Horizon 32, MPC update 1:
The source workload verified inner convergence. Two isolated
timing repetitions were performed per component.

| Component | Median (ms) | Numerical agreement |
|---|---:|---|
| controller_pre_admm | 2.4869435 | Pass |
| admm_setup | 2.2507385 | Fail |
| nominal_admm | 6.802562 | Fail |
| controller_post_admm | 2.7994425 | Pass |
| sls | 17.8875535 | Pass |

These isolated timings are preliminary. Failed replay timings
are diagnostic only. Components overlap, and independent
compilation changes fusion and memory behavior. Do not sum
these timings or treat them as integrated solver latency.

The horizon-110 experiment used six MPC updates, an SLS cap
of 60, FP32 precision and dt = 0.03 seconds.

Inner convergence verified at updates 0, 1 and 5, but not at
updates 2, 3 and 4.

Component capture failed at both selected updates (1 and 5).
No validated horizon-110 component fixtures or component
timings were produced. No warmed full-update samples were
available in this run.

## Reference fixtures

Validated replay fixtures are available under:

fixtures/horizon32/update-1/

Components:
- controller_pre_admm
- controller_post_admm
- sls

Each fixture contains:
- arrays.npz: named input and expected output arrays.
- metadata.json: shapes, dtypes, weak types, solver settings,
  convergence information and source provenance.

The fixtures were generated at commit d7e7f54. All three
passed the original numerical replay checks and came from a
verified-converged workload.

The numerical comparison uses rtol=1e-5 and atol=1e-6.
Shapes, dtypes, nonfinite values and boolean convergence
flags must also be checked according to the reference harness.

These fixtures are initial correctness targets, not evidence
of correctness across every horizon or operating condition.

## Using the fixtures for CUDA development

Load an identical set of input arrays into the candidate
implementation. Execute the corresponding mathematical
operations and compare every required output against the
expected arrays.

The keys in arrays.npz are named input_<name> and
expected_<name>. The component argument and output ordering
is defined by SCHEMAS in benchmarks/rti_components.py.

Use metadata.json to determine tensor dimensions, data types,
solver settings and the capture boundary.

An NPZ archive can be inspected with NumPy. A native CUDA
fixture-loading and comparison harness is still to be
implemented.

Standalone component test kernels are encouraged for local
correctness checks. The intended production architecture
uses coordinated device functions and reusable workspace
rather than independent launches for every small operation.

## Known limitations

1. ADMM isolated replay disagrees with the integrated capture.

   Phase 2 and Phase 3 isolated executions agree on the
   captured inputs under the configured tolerances.
   All compared nominal ADMM executions converged in 20
   iterations on the diagnostic workload.

   This supports compilation-context sensitivity but does
   not conclusively establish its root cause. Numerical
   differences cannot be dismissed simply because the
   convergence flags agree.

2. Horizon-110 capture equivalence is unresolved.

   The instrumented solver disagreed with the ordinary
   solver before component profiling could begin.

   At update 1, X, U, V, w, y, mu and diagnostic agreement
   failed. At update 5, V and w failed, while diagnostics
   agreed.

3. SLS convergence at later RTI updates remains unresolved.

   Discuss solver convergence, warm starts, residual
   behavior and iteration limits with the research mentor.
   Inner convergence alone does not establish physical
   feasibility or closed-loop safety.

4. Wrapper recompilation affects observed full-update latency.

   Use the warmed timing populations and compile-event
   records rather than mixing cold compilation with
   steady-state execution measurements.

Experimental ADMM fixtures are stored separately under
benchmarks/experimental_fixtures/phase3/admm/. They are not
certified correctness references.

## Optimization candidates

These are research directions rather than confirmed
bottleneck rankings.

- Controller synthesis: TVLQR and disturbance-response
  propagation, including repeated controller construction.
- ADMM setup: augmented costs, matrix factors, Riccati
  caches, feedback gains and adaptive-rho rebuilds.
- Associative scans: parallel recursions and rollout.
- Constraint tightening: tensor structure and fused reductions.
- Memory management: reusable buffers, coalesced accesses,
  reduced allocations and intermediate global-memory traffic.
- Kernel fusion: reduce launch overhead while maintaining
  occupancy and efficient synchronization.
- Wrapper compilation: eliminate unnecessary recompilation
  in the JAX reference.

Profile representative workloads before selecting
optimizations. Preserve equivalent mathematical work,
precision and convergence requirements.

## CUDA performance comparison

Measure at least:
- End-to-end solver latency on equivalent workloads.
- Warmed component execution times for local analysis.
- Kernel launch counts and intermediate memory traffic.
- Memory footprint and workspace requirements.
- Numerical error and nonfinite values.
- Iteration counts, residuals and convergence.
- Physical trajectory defects and constraint violations.

Report compilation/startup and warmed execution separately.
Use CUDA events for device execution measurements and
synchronized host timing for end-to-end latency.

Do not report speedup obtained by performing fewer solver
iterations, changing tolerances or returning invalid outputs
without explicitly accounting for the changed workload.

## Team development workflow

- benchmark/rti-v1: frozen JAX reference.
- cuda/integration: shared CUDA integration branch.
- cuda/ishan: Ishan's development branch.
- cuda/austin: Austin's development branch.
- cuda/sneha: Sneha's development branch.
- cuda/anish: Anish's development branch.

Each developer has a separate checkout on the lab server
under /home/ors/gpu_sls_acceleration_team/.

Before implementing production device functions, agree on
the common memory layout, workspace, interfaces, thread/block
organization, synchronization, convergence and test contracts.

Submit tested changes to cuda/integration through pull
requests. Keep experimental changes off the reference branch.

The lab GPU is shared. Coordinate performance experiments
to avoid competing GPU workloads.

## Experimental reports

reports/phase1/:
Initial RTI and convergence experiments.

reports/phase2/:
Warmed core timing and compilation experiments.

reports/horizon32/:
Component smoke-test provenance, timings and validation.

reports/horizon110/:
Representative workload and capture failure reports.

reports/admm/:
Phase 2 versus Phase 3 isolated replay verification.

## Next milestones

1. Agree on a shared CUDA execution architecture.
2. Implement a native fixture-loading and validation harness.
3. Port mathematical components as coordinated device functions.
4. Validate individual components against reference fixtures.
5. Integrate components into the CUDA solver.
6. Establish representative horizon-110 correctness and timing.
7. Profile, optimize and compare against the JAX baseline.

## Phase 2 quantitative performance baseline

Horizon 110, SLS iteration cap 60, FP32.
Source commit: 89353ae.

| Warmed core timing | Median (ms) | Samples |
|---|---:|---:|
| With printing, all | 1361.095620 | 5 |
| Without printing, all | 1342.247906 | 5 |
| With printing, verified | 722.776251 | 2 |
| Without printing, verified | 712.125729 | 2 |

The verified subsequent updates were 1 and 5.

The preliminary verified print-free core reference is
712.126 ms. This is based on only two verified workloads
and is not a statistically robust performance estimate.

No warmed full-update samples or matched warmed timing
populations were available. These results do not establish
steady-state end-to-end MPC latency.

Future CUDA speedup measurements must compare equivalent
workloads, execution boundaries, precision, numerical
accuracy and convergence requirements.

Full results are preserved in:
reports/phase2/core-110-sls60/

## Quick start for developers

From your individual repository checkout:

```bash
source /home/ors/.local/share/gpu_sls-env-report/activate.sh
python -B benchmarks/rti_benchmark.py --mode imports
```

Run the benchmark infrastructure unit tests:

```bash
python -B -m unittest discover -s benchmarks/tests -v
```

Inspect the packaged controller fixture:

```bash
python -B - <<'PY'
import numpy as np
from pathlib import Path

fixture = Path(
    "benchmarks/reference_fixtures/phase3/"
    "fixtures/horizon32/update-1/controller_pre_admm"
)

with np.load(fixture / "arrays.npz", allow_pickle=False) as data:
    for key in data.files:
        print(key, data[key].shape, data[key].dtype)
PY
```

For JAX replay instructions, see benchmarks/README.md.
Replace its nominal ADMM example fixture path with:

benchmarks/reference_fixtures/phase3/fixtures/horizon32/update-1/controller_pre_admm

For native CUDA development, use the installed CUDA toolkit
at /usr/local/cuda-12.6 with compute capability sm_86.

Native CUDA smoke testing passed on the RTX 3060 Laptop GPU.
The device has 30 streaming multiprocessors and reports
cooperative kernel launch support.

Keep verbose benchmark output in log files and inspect the
generated JSON reports. Use a new output directory for each
benchmark invocation.

The native CUDA fixture harness and common device interfaces
remain development milestones.
