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
