"""Run from a fresh interpreter so source selection precedes every solver import."""
import argparse
import copy
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from functools import partial
from importlib import metadata
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from source_isolation import select_source, verify_origins

ROOT = Path(__file__).resolve().parents[1]
WARM = ("X0", "U0", "V0", "w", "y", "rho", "h_ct_ws", "beta_ws", "mu_ws",
        "Phi_x_ws", "Phi_u_ws")
RAW = ("X", "U", "V", "w", "y", "rho", "backoffs", "Phi_x", "Phi_u", "beta", "mu")
RTOL, ATOL = 1e-5, 1e-6


def warm_state(controller):
    return {name: getattr(controller, name) for name in WARM}


def diagnostic_record(events, ordinary_log, agreement):
    outer, sls, admm = [], [], []
    for kind, values in events:
        if kind == "sqp":
            i, nominal = values
            outer.append({"iteration": i, "branch": "nominal" if nominal else "robust"})
        elif kind == "sls":
            i, metric, converged = values
            sls.append(dict(iteration=int(i), metric=metric, converged=converged))
        elif kind == "admm":
            i, rp, rd, ep, ed, ok = values
            admm.append(dict(iterations=i, primal=rp, dual=rd, primal_threshold=ep,
                             dual_threshold=ed, converged=ok))
    signature = [(int(i), ok == "True") for i, ok in re.findall(
        r"ADMM done: Total Iterations=(\d+) converged=(True|False)", ordinary_log)]
    same_work = signature == [(a["iterations"], a["converged"]) for a in admm]
    all_admm = bool(admm) and all(a["converged"] for a in admm)
    sls_ok = bool(sls) and sls[-1]["converged"]
    accepted = (agreement and same_work and len(outer) == 1 and outer[0]["branch"] == "robust"
                and len(admm) == len(sls) and all_admm and sls_ok)
    return dict(outer=outer, outer_count=len(outer), sls=sls, sls_count=len(sls), admm=admm,
                ordinary_admm_signature=signature, ordinary_work_matches=same_work,
                all_admm_converged=all_admm, sls_converged=sls_ok,
                numerical_agreement=agreement, inner_convergence_verified=accepted)


def measured_update(controller, inputs, jax):
    jax.block_until_ready((inputs, warm_state(controller), controller.config.W,
                           controller.config.u_ref, controller.obstacles))
    jax.effects_barrier()
    log = io.StringIO()
    with redirect_stdout(log):
        start = time.perf_counter_ns()
        output = controller.run(*inputs)
        jax.block_until_ready((output, warm_state(controller)))
        jax.effects_barrier()
        ms = (time.perf_counter_ns() - start) / 1e6
    return output, ms, log.getvalue()


def capture_solve(controller):
    # Save references only. This includes unshifted duals that run() doesn't return.
    solve = controller._solve
    def observed(*args):
        controller.raw = solve(*args)
        return controller.raw
    controller._solve = observed


def compare(ordinary, replay, outputs, replay_outputs):
    import numpy as np
    # Include the public return and every value used by the following update.
    pairs = [(f"solve.{k}", a, b) for k, a, b in zip(RAW, ordinary.raw, replay.raw, strict=True)]
    pairs += [(k, getattr(ordinary, k), getattr(replay, k)) for k in WARM]
    pairs += [(f"run.{i}", a, b) for i, (a, b) in enumerate(zip(outputs, replay_outputs, strict=True))]
    failed = []
    for name, a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        if (a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all()
                or not np.isfinite(b).all() or not np.allclose(a, b, rtol=RTOL, atol=ATOL)):
            failed.append(name)
    return failed


def json_value(value):
    # Strict JSON, including diagnostics when an update diverges.
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_json(path, data):
    path.write_text(json.dumps(json_value(data), indent=2, allow_nan=False) + "\n")


def rollout(args, device, provenance, gpu_info):
    import jax
    import numpy as np
    from gpu_sls.gpu_sqp import sqp
    from rti_scenario import build_scenario, reference_window

    controller, model, x, goal, reference = build_scenario(
        ROOT, args.horizon, args.sls_limit, args.admm_limit)
    events = []
    def record(kind, *values):
        events.append((kind, [v.item() for v in values]))

    replay = copy.copy(controller)
    replay.sls_config = replace(controller.sls_config, diagnostic_hook=record)
    replay._solve = jax.jit(partial(sqp, replay.sls_config, controller.sqp_config,
                                    controller.admm_config, model.cost, model.dynamics,
                                    None, controller.constraints, controller.disturbance))
    capture_solve(controller)
    capture_solve(replay)
    dt = jax.device_put(controller.config.dt, device)
    plant = jax.jit(model.rigid_body_3d_step)
    run_dir = args.output_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    files = [*Path(__file__).parent.glob("*.py"), ROOT / "examples/quadrotor/quadrotor.py",
             *(ROOT / "src/gpu_sls").glob("*.py"), ROOT / "src/gpu_sls/utils/constraint_utils.py"]
    hashes = {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    write_json(run_dir / "manifest.json", dict(source_sha256=hashes,
        source=provenance, gpu=gpu_info, python=sys.version, executable=sys.executable,
        device=str(device), versions={p: metadata.version(p) for p in ("jax","jaxlib","numpy","scipy")},
        horizon=args.horizon, updates=args.updates, dt=controller.config.dt, precision="float32",
        sls=asdict(controller.sls_config), sqp=asdict(controller.sqp_config),
        admm=asdict(controller.admm_config), comparison=dict(rtol=RTOL, atol=ATOL),
        reference_horizon=110, plant_disturbance="zero", initialization="hover at initial state",
        environment={k:os.getenv(k) for k in ("CUDA_VISIBLE_DEVICES","JAX_PLATFORMS","XLA_FLAGS",
                                              "XLA_PYTHON_CLIENT_PREALLOCATE","JAX_ENABLE_COMPILATION_CACHE")}))
    rows = []
    for step in range(args.updates):
        inputs = (x, reference_window(reference, goal, step, args.horizon), dt)
        # All JAX arrays are immutable. Keep the exact pre-update leaves for replay.
        for name, value in warm_state(controller).items():
            setattr(replay, name, value)
        if not all(v.devices() == {device} for v in (*inputs, *warm_state(controller).values())):
            raise RuntimeError("MPC inputs must reside on the selected GPU")
        output, ms, ordinary_log = measured_update(controller, inputs, jax)
        with (run_dir / "ordinary.log").open("a") as stream:
            stream.write(f"update {step}\n{ordinary_log}")

        events.clear()
        with redirect_stdout(io.StringIO()):
            diagnostic_output = replay.run(*inputs)
            jax.block_until_ready((diagnostic_output, warm_state(replay)))
            jax.effects_barrier()
        failures = compare(controller, replay, output, diagnostic_output)
        diag = diagnostic_record(events, ordinary_log, not failures)
        u, X, U = output[:3]
        x_next = plant(x, u, dt)
        predicted = jax.vmap(plant, in_axes=(0, 0, None))(X[:-1], U, dt)
        # The terminal stage has state constraints only for physical validation.
        box_g = jax.vmap(controller.constraints)(X[:-1], U, jax.numpy.arange(len(U)))
        terminal_g = controller.constraints(X[-1], U[-1], len(U))[:2*X.shape[1]]
        obs = np.asarray(controller.obstacles)
        clearance = np.linalg.norm(np.asarray(X)[:, None, :2] - obs[:, :2], axis=-1) - obs[:, 2]
        row = dict(box_violation=float(max(0., np.max(box_g), np.max(terminal_g))),
                   min_obstacle_clearance=float(np.min(clearance)), step=step, phase="startup" if step == 0 else "subsequent",
                   latency_ms=ms, actual_state=np.asarray(x).tolist(), control=np.asarray(u).tolist(),
                   next_state=np.asarray(x_next).tolist(), diagnostics=diag,
                   agreement_failed_leaves=failures,
                   initial_defect=float(np.max(np.abs(np.asarray(X[0]-x)))),
                   dynamics_defect=float(np.max(np.abs(np.asarray(predicted-X[1:])))))
        rows.append(row)
        with (run_dir / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(json_value(row), allow_nan=False) + "\n")
        print(f"update {step} ({row['phase']}): {ms:.3f} ms, "
              f"inner convergence verified={diag['inner_convergence_verified']}", flush=True)
        x = x_next
        if not np.isfinite(np.asarray(x)).all():
            break

    def stats(samples):
        if not samples:
            return dict(count=0, q1_ms=None, median_ms=None, q3_ms=None)
        q1, median, q3 = np.quantile(samples, [.25,.5,.75], method="linear")
        return dict(count=len(samples), q1_ms=float(q1), median_ms=float(median), q3_ms=float(q3))

    verify_origins(ROOT)
    verified = [r for r in rows[1:] if r["diagnostics"]["inner_convergence_verified"]
                and np.isfinite(r["next_state"]).all()]
    passed = len(rows) == args.updates and all(r["diagnostics"]["inner_convergence_verified"]
                                               and np.isfinite(r["next_state"]).all() for r in rows)
    write_json(run_dir / "summary.json", dict(startup_ms=rows[0]["latency_ms"],
               subsequent_all=stats([r["latency_ms"] for r in rows[1:]]),
               subsequent_verified_inner_solves=stats([r["latency_ms"] for r in verified]),
               all_updates_verified=bool(passed)))
    return 0 if passed else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("imports", "rollout"))
    p.add_argument("--horizon", type=int, default=110)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--sls-limit", type=int, default=10)
    p.add_argument("--admm-limit", type=int, default=400)
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()
    if min(args.horizon, args.updates, args.sls_limit, args.admm_limit) < 1:
        p.error("horizon, updates and iteration limits must be positive")
    if args.mode == "rollout" and args.output_dir is None:
        p.error("--output-dir is required for rollout")
    os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    import jax
    jax.config.update("jax_enable_x64", False)
    try:
        devices = jax.devices("gpu")
    except RuntimeError as exc:
        raise RuntimeError("RTX 3060 Laptop GPU required: JAX CUDA initialization failed") from exc
    if len(devices) != 1 or "RTX 3060 Laptop" not in devices[0].device_kind:
        raise RuntimeError(f"Expected one visible RTX 3060 Laptop GPU, found {devices}")
    info = subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version,uuid",
                                    "--format=csv,noheader"], text=True).strip()
    with jax.default_device(devices[0]):
        provenance = select_source(ROOT)
        if args.mode == "imports":
            print(json.dumps(dict(source=provenance, python=sys.version, jax=jax.__version__,
                                  device=devices[0].device_kind, gpu=info), indent=2))
            return 0
        return rollout(args, devices[0], provenance, info)


if __name__ == "__main__":
    sys.exit(main())
