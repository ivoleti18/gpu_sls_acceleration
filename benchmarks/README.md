# Quadrotor RTI benchmark

Run from the dedicated checkout after activating the lab environment. Each invocation needs a fresh Python process. The imports command prints the repository revision, iLQR revision, loaded solver paths, Python/JAX version, GPU model, VRAM and driver. Check Python 3.11, JAX 0.8.1 and approximately 6144 MiB against the lab configuration.

```bash
cd /home/ors/gpu_sls_acceleration_team/rti-benchmark
source /home/ors/.local/share/gpu_sls-env-report/activate.sh
python -B benchmarks/rti_benchmark.py --mode imports
python -B benchmarks/rti_benchmark.py --mode rollout --horizon 32 --updates 2 --output-dir benchmarks/results/smoke-32
python -B benchmarks/rti_benchmark.py --mode rollout --horizon 110 --updates 11 --output-dir benchmarks/results/rti-110
python -B benchmarks/rti_benchmark.py --mode rollout --horizon 110 --updates 6 --sls-limit 20 --print-free-core --output-dir benchmarks/results/core-110-sls20
```

Each rollout requires a new output directory. Exit 2 after writing a summary means at least one update failed the inner convergence or agreement checks. Inspect updates.jsonl even on failure.

## Scenario and timing

The model loader selects the example's physical constants, dynamics, cost and reference functions without importing its plotting and global cache settings. The solver uses float32, the example's obstacle, box limits, weights, disturbance matrix and 0.03 s timestep. The simulated plant uses the zero realization of that disturbance and the ordinary solver's first control without clipping. The initial guess holds the plant at its initial pose with hover thrust. The upstream straight line reference takes 110 steps, regardless of the benchmark horizon. At update k the window starts at reference sample k. After the last example sample it holds the goal with zero velocity.

Each update takes one robust SQP step, with zero initial nominal steps, FastSLS and internal RTI enabled, both warm starts enabled and line search disabled. The proposed SLS calibration cap is 10 (example 2), with tolerance 0.01. ADMM uses the example's absolute/relative tolerances 0.1/0.01, initial rho 1, maximum rho 1e6 and update frequency 25. Set the caps with `--sls-limit` and `--admm-limit`. ADMM's counter starts at 1 and its loop condition is strict. A limit of 400 allows 399 executed iterations. A solver may satisfy its predicate on its last permitted iteration.

Update zero advances the plant and records startup latency, including first-call compilation. Every full update times the public Python run method and includes any compilation it triggers. Inputs are ready on the device at entry. Timing ends after the full public output, updated controller arrays and debug-print effects complete. The original ADMM prints go to a memory buffer during timing and then to ordinary.log.

Each update captures the exact arguments passed to `_solve()`, including the pre-update warm starts. After the full-update timer stops, each replay variant explicitly lowers and compiles an executable and runs one untimed warm-up the first time it sees that signature. Subsequent replays reuse that executable. The replay timer covers the compiled call, synchronization of all solver outputs and completion of print effects if enabled. `lower_and_compile_ms` measures the one-time wall time to obtain the executable and may include an in-process cache hit. It is null on reuse. The CLI adds `--print-free-core` to measure the same solver without the ADMM print. Ordinary MPC, diagnostic replay, and the default core replay retain printing.

Each row records shapes, dtypes, weak types, device commitment, sharding and layout, plus the first update with that signature and the arguments that changed since the previous update. The explicitly device-placed timestep and the transition from initial guesses to JIT-produced warm starts and plant state make a change in commitment a plausible cause of the second compilation. Use the observed signatures and compile events to check that on the GPU. The ordinary and diagnostic calls use separate JITs. JAX 0.8.1 backend compile events and durations are collected separately for calls inside `_solve()` and the surrounding wrapper. The benchmark disables JAX's persistent compilation cache for the rollout process. Existing in-process caching still applies.

Replay, validation, plant simulation and file writes occur between full updates. These are host-observed latencies with output synchronization. The difference between core and full-update latencies is not an exclusive wrapper timing. The print-enabled and print-free replays can also differ in compiler output.

## Reading a result

* manifest.json records revisions, local changes, solver origins, source hashes, full solver configurations, runtime versions and GPU details.
* updates.jsonl records the startup and each later latency, current state, applied control, next state, initial/dynamics defects, box violation and minimum signed obstacle clearance at plan nodes. Inspect physical errors independently of inner convergence.
* Each update's diagnostic replay starts with the ordinary update's saved warm arrays and the same state, reference and dt. It emits one SQP event per search direction, one SLS event per iteration and one ADMM summary per solve. ADMM records its terminal infinity-norm residuals and actual stopping thresholds. SLS records the scaled maximum change in the nominal state/control increments. Ordered scalar callbacks run only in replay.
* Inner convergence verification requires one robust SQP step, one successful ADMM call per SLS iteration, and a successful final SLS predicate. The entire unshifted solve, public return, and updated warm arrays must be finite and agree leafwise (float32 allclose, rtol 1e-5, atol 1e-6). The ordinary solver's printed ADMM counts and flags must match in order. A mismatch leaves replay diagnostics available with attribution withheld.
* Each core replay compares all eleven raw outputs against the ordinary call. The print-enabled replay also checks the ordered ADMM count and convergence flags from its own log. The print-free replay has no direct count measurement. Its iteration and convergence attribution relies on numerical agreement with the ordinary call and the ordinary/diagnostic checks.
* summary.json preserves the original startup and subsequent fields, which can include compilation. In `warmed_timings`, full updates exclude startup and any update with an observed ordinary backend compile event, including wrapper compiles. Core replay statistics use subsequent updates and exclude replay preparation. `matched_warmed_timings` uses the same warmed full-update steps across all modes and requires agreement/convergence in all modes for its verified subset. Q1/median/Q3 use linear interpolation. Check the step lists and counts. Empty populations have null quartiles.

The benchmark preserves the upstream horizon shift (beta shifts on its first axis, Phi is carried directly) and scaled-dual handling. The outer SQP convergence branch can apply a full trajectory step while retaining earlier warm values. These behaviors permit measurement of the current implementation. They limit what a small SLS metric establishes about physical feasibility and warm-start quality. Examine trajectory defects, clearance and violations before interpreting latency as useful control performance.

## Local verification without JAX

```bash
python3 -B -m unittest discover -s benchmarks/tests -v
python3 -B benchmarks/rti_benchmark.py --help
python3 -m compileall -q benchmarks src/gpu_sls/gpu_admm.py src/gpu_sls/gpu_sls.py src/gpu_sls/gpu_sqp.py
git diff --check
```

## Isolated component replay

Run the short smoke test first. It allows capped workloads so the capture path can be exercised at a low iteration limit. The representative run selects zero-based updates 1 and 5, and skips them individually unless the ordinary solve and diagnostics verify inner convergence.

```bash
cd /home/ors/gpu_sls_acceleration_team/rti-benchmark
source /home/ors/.local/share/gpu_sls-env-report/activate.sh
python -B benchmarks/rti_benchmark.py --mode components \
  --horizon 32 --updates 2 --component-steps 1 --sls-limit 3 \
  --component-repeats 2 --include-unverified-components --save-component-fixtures \
  --output-dir benchmarks/results/components-smoke
python -B benchmarks/rti_benchmark.py --mode components \
  --horizon 110 --updates 6 --sls-limit 60 --component-steps 1 5 \
  --component-repeats 5 --save-component-fixtures \
  --output-dir benchmarks/results/components-110
```

The mode runs the usual ordinary MPC and diagnostic passes. It skips Phase 2 core timings. After a selected ordinary update finishes, a third pass starts with the exact same solver arguments. Ordered callbacks capture the complete SLS boundary and only the requested SLS iteration (one-based, default 1) for the inner components. Before timing, the third pass must match all ordinary solver outputs, the diagnostic sequence, counts and flags. Residuals and metrics are compared numerically with the usual tolerances. A missing selected iteration is reported, for example if SLS stops earlier than requested.

The four boundaries produce five records per selected update.

- **`sls`** calls `sls_solve_gpu` with the linearized costs, dynamics and constraints, plus the warm starts and disturbance/tube inputs supplied by SQP. The output contains all 13 SLS return values, including the trajectory increments, tube state and convergence flags.
- **`controller_pre_admm` and `controller_post_admm`** call `get_controller` with the cost bars, linear dynamics, regular constraint Jacobians, disturbance matrix and phase-specific eta weights. Both include controller cost construction, TVLQR and response propagation. They return the two disturbance response tensors.
- **`nominal_admm`** calls `constrained_solve` with the quadratic subproblem, linear dynamics, tightened constraints and the current `w,y,rho`. It returns the state/control increments, dual state and convergence flag. This is the nominal subproblem inside robust SLS and includes initial setup, ADMM iterations and any adaptive-rho rebuilds.
- **`admm_setup`** calls `prepare_admm` with the same subproblem inputs except the affine dynamics vector `c`, which setup does not use. It returns padded and shifted problem data, augmented costs, the ACP scan cache, matrix factors/products, Riccati values and the initial gain. The loop's zero/inf buffers and counter initialization stay in `constrained_solve`. The setup replay materializes all cache leaves, including those the integrated compiler may eliminate.

Each workload gets its own raw samples and linear Q1, median and Q3. Each callable is compiled and warmed before timing, has no capture or print callbacks in the baseline, and blocks on all outputs and effects. The harness checks every timed output against the captured output, including array shapes, dtypes and exact boolean flags. Convergence counts describe the diagnostic/capture pass. Print-free repeats check numerical agreement and returned flags. Compare repeated timings within one frozen workload first, and compare baselines and candidates on the same fixture. Independent component timings reflect separate compiler fusion and memory behavior and do not sum to integrated solver latency.

`components.json` records captures, skipped updates, provenance, convergence status, and timings. `component_summary.json` lists complete, failed and unreached updates. Exit 2 means no complete capture, a failed capture or comparison, or a requested update that was never reached. Capped and other unverified workloads appear only with the explicit inclusion flag and carry their own labels. The existing rollout exit convention still applies to `--mode rollout`.

### Compare a candidate on a saved fixture

Fixture directories under `fixtures/update-N/COMPONENT` contain `arrays.npz` and `metadata.json`. Inputs are ordered according to `SCHEMAS` in `rti_components.py`. Array keys are named `input_<name>` and `expected_<name>`. The output may be a JAX pytree whose leaves are in the expected order. Metadata includes shapes and dtypes, static solver settings and the source revisions. The replay reconstructs the captured dtype and weak scalar type on the selected device. The run's `manifest.json` has the remaining source and GPU details. Generated fixtures and results belong under ignored `benchmarks/results/`.

Use the lab environment and run the following from the repository root. For a candidate, replace the `baseline_component(...)` assignment with an array-only JAX callable in the same argument order.

```bash
PYTHONPATH=benchmarks JAX_PLATFORMS=cuda,cpu python -B - <<'PY'
from pathlib import Path
import jax
from source_isolation import select_source
from rti_components import load_fixture, baseline_component, replay_component

root = Path.cwd()
jax.config.update("jax_enable_x64", False)
jax.config.update("jax_enable_compilation_cache", False)
select_source(root)
from gpu_sls.gpu_admm import ADMMConfig
from gpu_sls.gpu_sls import SLSConfig

fixture = root / "benchmarks/results/components-110/fixtures/update-1/nominal_admm"
record, inputs, expected = load_fixture(fixture)
candidate = baseline_component(record["component"], ADMMConfig(**record["admm"]),
                               SLSConfig(**record["sls"]))
result = replay_component(candidate, record, inputs, expected, 5, jax, jax.devices("gpu")[0])
print(result)
assert result["numerical_agreement"], result["disagreements"]
PY
```

To verify the ADMM extraction against the unmodified Phase 2 solver, use the same `nominal_admm` fixture and replace the candidate assignment above with this block. It loads only the pinned prior ADMM module into a temporary directory and runs the same numerical check. The prior and current iterations both use the pinned iLQR submodule.

```python
from functools import partial
import runpy
import subprocess
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    old_file = Path(tmp) / "phase2_admm.py"
    old_file.write_bytes(subprocess.check_output(
        ["git", "show", "89353ae:src/gpu_sls/gpu_admm.py"], cwd=root))
    old = runpy.run_path(str(old_file))
candidate = partial(old["constrained_solve"], old["ADMMConfig"](**record["admm"]),
                    debug_print=False)
```

Level 4 is deferred. A complete ADMM step replay would need the mutable iteration carry, the problem operands and examples with and without an adaptive-rho cache rebuild. Setup alone does not expose that boundary.

### Investigate ADMM replay disagreement

Failed ADMM replays automatically save their captured inputs and expected outputs
under `unverified_diagnostic_fixtures/update-N/COMPONENT`. These are diagnostic
fixtures even when the source MPC update converged. Each failed repetition lists
per-leaf errors in `components.json`. Maximum error and relative L2 error use
positions where both values are finite. The outside-tolerance count uses the
same comparison and tolerances as the pass/fail check.

Run the targeted smoke test, then verify the saved fixtures in a fresh process.
The component benchmark returns exit 2 if the replay disagreement reproduces.
The verifier accepts either the update directory containing both ADMM fixtures
or a single ADMM fixture directory.

```bash
cd /home/ors/gpu_sls_acceleration_team/rti-benchmark
source /home/ors/.local/share/gpu_sls-env-report/activate.sh
rti_admm_run=benchmarks/results/admm-replay-debug
python -B benchmarks/rti_benchmark.py --mode components \
  --horizon 32 --updates 2 --component-steps 1 --sls-limit 3 \
  --component-repeats 2 --include-unverified-components \
  --output-dir "$rti_admm_run"
python -B benchmarks/verify_admm_replay.py \
  "$rti_admm_run/unverified_diagnostic_fixtures/update-1" \
  > "$rti_admm_run/admm_verification.json"
```

The verifier checks restored array bytes and shared setup/nominal operands,
then compares the current and pinned Phase 2 isolated outputs against each
other and the integrated capture. For setup it runs the original inline setup
statements from Phase 2 with the same output boundary. For nominal ADMM it also
runs separate diagnostic executables to compare iteration count, terminal
residuals, thresholds and convergence. The report compares the diagnostic
outputs with the clean isolated outputs so you can see whether the callback
itself changes the result. The verifier completes successfully when it writes
the report, including reports with disagreements.
