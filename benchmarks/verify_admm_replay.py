"""Untimed comparison of captured ADMM fixtures with the pinned Phase 2 code."""
import argparse
import ast
from functools import partial
import json
import os
from pathlib import Path
import sys
from types import ModuleType

from rti_benchmark import ROOT, json_value
from rti_components import (ADMM_COMPONENTS, ADMM_DIAGNOSTICS, SCHEMAS, compare_outputs,
                            load_fixture, restore_inputs)
from source_isolation import git, select_source

PHASE2 = "89353ae"
SOURCE = "src/gpu_sls/gpu_admm.py"


def phase2_setup(source):
    """Expose the old inline setup verbatim, with the current setup output boundary."""
    tree = ast.parse(source)
    solve = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "constrained_solve")
    assignments = {stmt.targets[0].id: i for i, stmt in enumerate(solve.body)
                   if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)}
    args = ", ".join(["cfg", *SCHEMAS["admm_setup"][0]])
    helper = ast.parse(f"""def initial_setup({args}):
    return (R, r, M, f, (tilde_Q, tilde_q, tilde_R, tilde_r, tilde_M),
            cache, BRinv, MRinv, P, K)
""")
    helper.body[0].body[:0] = solve.body[assignments["T"]:assignments["init"]]
    return helper


def load_phase2(root):
    source = git(root, "show", f"{PHASE2}:{SOURCE}")
    module = ModuleType("_rti_phase2_admm")
    sys.modules[module.__name__] = module  # dataclass resolves its defining module
    exec(compile(source, f"{PHASE2}:{SOURCE}", "exec"), vars(module))
    exec(compile(phase2_setup(source), f"{PHASE2}:{SOURCE}:setup", "exec"), vars(module))
    return module


def execute(jax, fn, args):
    executable = jax.jit(fn).lower(*args).compile()
    outputs = executable(*args)
    jax.block_until_ready(outputs)
    jax.effects_barrier()
    return jax.tree.leaves(outputs)


def admm_with_diagnostics(jax, fn, cfg, args):
    events = []

    def record(event, *values):
        if event != "admm":
            raise RuntimeError(f"Unexpected diagnostic event {event}")
        events.append(dict(zip(ADMM_DIAGNOSTICS, (v.item() for v in values), strict=True)))

    outputs = execute(jax, partial(fn, cfg, debug_print=False, diagnostic_hook=record), args)
    if len(events) != 1:
        raise RuntimeError(f"Expected one ADMM call, observed {len(events)}")
    return outputs, events[0]


def compare_diagnostics(expected, actual):
    if expected is None:
        return None
    return compare_outputs(ADMM_DIAGNOSTICS, [expected[k] for k in ADMM_DIAGNOSTICS],
                           [actual[k] for k in ADMM_DIAGNOSTICS])


def verify_fixture(fixture, phase2, jax, device):
    import numpy as np
    from gpu_sls import gpu_admm

    record, inputs, expected = fixture
    kind = record["component"]
    names, out_names = SCHEMAS[kind]
    args = restore_inputs(record, inputs, jax, device)
    # Test whether the observed values survive archive loading and H2D reconstruction.
    mismatches = [name for name, host, dev in zip(names, inputs, args, strict=True)
                  if host.tobytes() != np.asarray(dev).tobytes()]
    current_cfg = gpu_admm.ADMMConfig(**record["admm"])
    phase2_cfg = phase2.ADMMConfig(**record["admm"])
    if kind == "admm_setup":
        current = execute(jax, partial(gpu_admm.prepare_admm, current_cfg), args)
        old = execute(jax, partial(phase2.initial_setup, phase2_cfg), args)
    else:
        current = execute(jax, partial(gpu_admm.constrained_solve, current_cfg, debug_print=False), args)
        old = execute(jax, partial(phase2.constrained_solve, phase2_cfg, debug_print=False), args)
    result = dict(reconstructed_value_mismatches=mismatches,
                  current_vs_capture=compare_outputs(out_names, expected, current),
                  phase2_vs_capture=compare_outputs(out_names, expected, old),
                  current_vs_phase2=compare_outputs(out_names, old, current))
    if kind == "nominal_admm":
        current_diag_outputs, current_diag = admm_with_diagnostics(
            jax, gpu_admm.constrained_solve, current_cfg, args)
        old_diag_outputs, old_diag = admm_with_diagnostics(jax, phase2.constrained_solve, phase2_cfg, args)
        captured = record.get("captured_admm", [])
        captured = captured[0] if len(captured) == 1 else None
        result["diagnostics"] = dict(
            captured=captured, current_isolated=current_diag, phase2_isolated=old_diag,
            current_vs_capture=compare_diagnostics(captured, current_diag),
            phase2_vs_capture=compare_diagnostics(captured, old_diag),
            current_vs_phase2=compare_diagnostics(old_diag, current_diag),
            current_hook_vs_clean=compare_outputs(out_names, current, current_diag_outputs),
            phase2_hook_vs_clean=compare_outputs(out_names, old, old_diag_outputs),
        )
    return result


def verify_shared_inputs(setup, nominal):
    """Check that the two captures agree on their common operands and configuration."""
    setup_meta, setup_args, _ = setup
    nominal_meta, nominal_args, _ = nominal
    nominal_indices = {name: i for i, name in enumerate(SCHEMAS["nominal_admm"][0])}
    differences = [name for name, arg in zip(SCHEMAS["admm_setup"][0], setup_args, strict=True)
                   if setup_meta["inputs"][name] != nominal_meta["inputs"][name]
                   or arg.tobytes() != nominal_args[nominal_indices[name]].tobytes()]
    setting_differences = [k for k in ("admm", "sls", "sqp", "mpc_update", "outer_sqp_iteration",
                                        "sls_iteration", "source_commit", "submodule_commit")
                           if setup_meta[k] != nominal_meta[k]]
    return dict(operand_differences=differences, metadata_differences=setting_differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="ADMM fixture or update directory containing ADMM fixtures")
    args = parser.parse_args()
    paths = ([args.fixture] if (args.fixture / "metadata.json").is_file() else
             [args.fixture / kind for kind in ADMM_COMPONENTS
              if (args.fixture / kind / "metadata.json").is_file()])
    fixtures = {}
    for path in paths:
        fixture = load_fixture(path)
        kind = fixture[0]["component"]
        if kind not in ADMM_COMPONENTS:
            parser.error("Only admm_setup and nominal_admm fixtures are supported")
        fixtures[kind] = fixture
    if not fixtures:
        parser.error("No ADMM fixtures found")

    os.environ["JAX_PLATFORMS"] = "cuda,cpu"
    import jax

    jax.config.update("jax_enable_x64", False)
    jax.config.update("jax_enable_compilation_cache", False)
    devices = jax.devices("gpu")
    if len(devices) != 1:
        parser.error(f"Expected one visible GPU, found {devices}")
    with jax.default_device(devices[0]):
        provenance = select_source(ROOT)
        legacy = load_phase2(ROOT)
        result = dict(phase2_commit=git(ROOT, "rev-parse", PHASE2),
                      current_commit=provenance["commit"], submodule_commit=provenance["submodule_commit"],
                      device=str(devices[0]), jax=jax.__version__,
                      components={kind: verify_fixture(f, legacy, jax, devices[0])
                                  for kind, f in fixtures.items()})
    if len(fixtures) == 2:
        result["capture_pair"] = verify_shared_inputs(fixtures["admm_setup"], fixtures["nominal_admm"])
    print(json.dumps(json_value(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
