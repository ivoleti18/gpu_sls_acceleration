"""Capture and replay a few GPU-SLS workloads from verified RTI updates."""
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from functools import partial
import io
import json
from pathlib import Path

from rti_timing import ATOL, RTOL, disagreements, measure_core, raw_pairs, solve_signature


ADMM_ARGS = "Q q R r M A B c C D f w y rho".split()
ADMM_COMPONENTS = ("admm_setup", "nominal_admm")
ADMM_DIAGNOSTICS = ("iterations", "primal", "dual", "primal_threshold", "dual_threshold", "converged")
CONTROLLER_ARGS = "Q R A B C D E eta_stage eta_f".split()
SCHEMAS = {
    "sls": (ADMM_ARGS + "E Q_bar R_bar obstacles primal_pos h_ct_ws beta_ws mu_ws Phi_x_ws Phi_u_ws".split(),
            "x u v w y rho sls_converged last_admm_converged h_ct Phi_x Phi_u beta mu".split()),
    "controller_pre_admm": (CONTROLLER_ARGS, ["Phi_x", "Phi_u"]),
    "controller_post_admm": (CONTROLLER_ARGS, ["Phi_x", "Phi_u"]),
    "nominal_admm": (ADMM_ARGS, "x u v w y rho mu converged".split()),
    "admm_setup": ([name for name in ADMM_ARGS if name != "c"],
                   ("R_padded r_padded M_padded f_shifted tilde_Q tilde_q tilde_R tilde_r tilde_M "
                    "cache_Ar cache_Al cache_ArC cache_AlP cache_Cn cache_Pn BRinv MRinv P K").split()),
}


def baseline_component(kind, admm, sls):
    """Return an array-only callable using the fixture's static solver settings."""
    from gpu_sls.gpu_admm import constrained_solve, prepare_admm
    from gpu_sls.gpu_sls import get_controller, sls_solve_gpu

    if kind == "sls":
        config = replace(sls, diagnostic_hook=None, component_hook=None, admm_debug_print=False)
        return lambda *args: sls_solve_gpu(admm, *args[:len(ADMM_ARGS)], config, *args[len(ADMM_ARGS):])
    if kind.startswith("controller_") and kind in SCHEMAS:
        return get_controller
    if kind == "nominal_admm":
        return partial(constrained_solve, admm, debug_print=False)
    if kind == "admm_setup":
        return partial(prepare_admm, admm)
    raise ValueError(f"Unknown component {kind}")


def save_fixture(directory, record, inputs, expected):
    import numpy as np

    directory.mkdir(parents=True, exist_ok=False)
    in_names, out_names = SCHEMAS[record["component"]]
    arrays = {f"input_{k}": a for k, a in zip(in_names, inputs, strict=True)}
    arrays.update({f"expected_{k}": a for k, a in zip(out_names, expected, strict=True)})
    np.savez_compressed(directory / "arrays.npz", **arrays)
    (directory / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")


def load_fixture(directory):
    """Load metadata, ordered host inputs, and flat expected output leaves."""
    import numpy as np

    directory = Path(directory)
    record = json.loads((directory / "metadata.json").read_text())
    in_names, out_names = SCHEMAS[record["component"]]
    with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
        inputs = tuple(arrays[f"input_{key}"] for key in in_names)
        expected = tuple(arrays[f"expected_{key}"] for key in out_names)
    return record, inputs, expected


def restore_inputs(record, inputs, jax, device):
    names, _ = SCHEMAS[record["component"]]
    args = []
    for name, value in zip(names, inputs, strict=True):
        spec = record["inputs"][name]
        if list(value.shape) != spec["shape"] or str(value.dtype) != spec["dtype"]:
            raise ValueError(f"Input {name} differs from fixture metadata")
        if spec["weak_type"] and value.ndim:
            raise ValueError(f"Weak nonscalar fixture input {name} is unsupported")
        arg = jax.device_put(value.item() if spec["weak_type"] else value, device)
        if arg.dtype != value.dtype or bool(arg.weak_type) != spec["weak_type"]:
            raise ValueError(f"Could not restore the dtype and weak type of {name}")
        args.append(arg)

    return tuple(args)


def leaf_error(expected, actual):
    """Quantify a failed comparison with the same tolerance and operand order."""
    import numpy as np

    expected, actual = np.asarray(expected), np.asarray(actual)
    finite_expected, finite_actual = np.isfinite(expected), np.isfinite(actual)
    info = dict(expected_shape=list(expected.shape), actual_shape=list(actual.shape),
                expected_dtype=str(expected.dtype), actual_dtype=str(actual.dtype),
                expected_nonfinite=int(np.count_nonzero(~finite_expected)),
                actual_nonfinite=int(np.count_nonzero(~finite_actual)),
                max_abs_error=None, relative_l2_error=None, max_abs_index=None,
                expected_at_max=None, actual_at_max=None,
                outside_tolerance_count=None, outside_tolerance_fraction=None)
    if expected.shape != actual.shape:
        return info

    close = np.isclose(expected, actual, rtol=RTOL, atol=ATOL)
    count = int(np.count_nonzero(~close))
    info.update(outside_tolerance_count=count,
                outside_tolerance_fraction=count / expected.size if expected.size else 0.)
    finite_indices = np.flatnonzero(finite_expected & finite_actual)
    if finite_indices.size:
        values = expected.ravel()[finite_indices].astype(np.float64)
        error = np.abs(values - actual.ravel()[finite_indices].astype(np.float64))
        peak = int(error.argmax())
        flat = finite_indices[peak]
        expected_norm = float(np.linalg.norm(values))
        error_norm = float(np.linalg.norm(error))
        info.update(max_abs_error=float(error[peak]),
                    relative_l2_error=error_norm / expected_norm if expected_norm
                    else (0. if error_norm == 0. else None),
                    max_abs_index=[int(i) for i in np.unravel_index(flat, expected.shape)],
                    expected_at_max=expected.ravel()[flat].item(),
                    actual_at_max=actual.ravel()[flat].item())
    return info


def compare_outputs(names, expected, actual):
    if len(actual) != len(expected):
        return dict(failed_outputs=["output_leaf_count"],
                    expected_leaf_count=len(expected), actual_leaf_count=len(actual))
    pairs = list(zip(names, expected, actual, strict=True))
    failed = disagreements(pairs)
    return dict(failed_outputs=failed,
                output_errors={name: leaf_error(a, b) for name, a, b in pairs if name in failed})


def replay_component(candidate, record, inputs, expected, repeats, jax, device):
    """Compile, warm and time an array-only candidate, checking every output leaf."""
    import numpy as np

    if repeats < 1:
        raise ValueError("repeats must be positive")
    names, out_names = SCHEMAS[record["component"]]
    args = restore_inputs(record, inputs, jax, device)
    compiled = {}
    solver = jax.jit(candidate)
    signature = solve_signature(args, names)
    failed, samples = [], []
    compile_ms = None
    for repeat in range(repeats):
        outputs, ms, setup_ms, log = measure_core(solver, args, signature, compiled, jax)
        if repeat == 0:
            compile_ms = setup_ms
        samples.append(ms)
        comparison = compare_outputs(out_names, expected, jax.tree.leaves(outputs))
        if log:
            comparison["failed_outputs"].append("unexpected_stdout")
        if comparison["failed_outputs"]:
            failed.append(dict(repeat=repeat, **comparison))
    q1, median, q3 = np.quantile(samples, [.25, .5, .75], method="linear")
    return dict(measurement="isolated_replay", samples_ms=samples, q1_ms=float(q1),
                median_ms=float(median), q3_ms=float(q3), lower_and_compile_ms=compile_ms,
                numerical_agreement=not failed, disagreements=failed)


def convergence_label(diagnostics, limit):
    if diagnostics["inner_convergence_verified"]:
        return "verified_converged"
    if (diagnostics["numerical_agreement"] and diagnostics["ordinary_work_matches"]
            and diagnostics["all_admm_converged"] and not diagnostics["sls_converged"]
            and diagnostics["sls_count"] == limit):
        return "capped_nonconverged"
    return "unverified"


def same_diagnostics(expected, actual):

    if len(expected) != len(actual):
        return False
    for (kind, reference), (observed, values) in zip(expected, actual, strict=True):
        if kind != observed or reference[0] != values[0] or reference[-1] != values[-1]:
            return False
        if disagreements([(kind, reference[1:-1], values[1:-1])]):
            return False
    return True


class ComponentBench:
    def __init__(self, args, controller, solver_factory, provenance, jax, device):
        self.args = args
        self.jax = jax
        self.device = device
        self.provenance = provenance
        self.admm = controller.admm_config
        self.sls = controller.sls_config
        self.captures = {}
        self.events = []
        self.config = replace(self.sls, component_hook=self.capture, diagnostic_hook=self.diagnostic,
                              capture_sls_iteration=args.component_sls_iteration, admm_debug_print=False)
        self.solve = solver_factory(self.config)
        self.rows = []

    def capture(self, kind, weak_types, iteration, inputs, outputs):
        import numpy as np

        if kind in self.captures:
            raise RuntimeError(f"Repeated component capture for {kind}")
        self.captures[kind] = (int(iteration), weak_types,
                               tuple(np.array(a) for a in inputs),
                               tuple(np.array(a) for a in self.jax.tree.leaves(outputs)))

    def diagnostic(self, kind, *values):
        self.events.append((kind, [v.item() for v in values]))

    def run(self, step, controller, diagnostics, ordinary_events):
        label = convergence_label(diagnostics, self.sls.max_sls_iterations)
        row = dict(step=step, workload=label, components={})
        self.rows.append(row)
        if label != "verified_converged" and not self.args.include_unverified_components:
            row["status"] = "skipped_unverified"
            return

        self.captures.clear()
        self.events.clear()
        with redirect_stdout(io.StringIO()):
            outputs = self.solve(*controller.solve_args)
            self.jax.block_until_ready(outputs)
            self.jax.effects_barrier()
        row["capture_failed_outputs"] = disagreements(raw_pairs(controller.raw, outputs))
        row["capture_diagnostics_match"] = same_diagnostics(ordinary_events, self.events)
        if row["capture_failed_outputs"] or not row["capture_diagnostics_match"]:
            row["status"] = "capture_disagreed"
            return

        missing = sorted(SCHEMAS.keys() - self.captures.keys())
        row["missing_components"] = missing
        if "sls" not in self.captures:
            row["status"] = "capture_incomplete"
            return
        outer = self.captures["sls"][0]
        captured_admm = [dict(zip(ADMM_DIAGNOSTICS, values, strict=True))
                         for kind, values in self.events if kind == "admm"]
        for kind, (iteration, weak_types, inputs, expected) in self.captures.items():
            in_names, out_names = SCHEMAS[kind]
            sls_iteration = None if kind == "sls" else iteration
            record = dict(component=kind, mpc_update=step, outer_sqp_iteration=outer,
                          sls_iteration=sls_iteration,
                          controller_phase=(kind.removeprefix("controller_")
                                            if kind.startswith("controller_") else None),
                          horizon=self.args.horizon, precision="float32", workload=label,
                          source_commit=self.provenance["commit"],
                          source_git_status=self.provenance["git_status"],
                          submodule_commit=self.provenance["submodule_commit"],
                          sqp=asdict(controller.sqp_config), sls=asdict(self.sls), admm=asdict(self.admm),
                          captured_sls_count=diagnostics["sls_count"],
                          captured_sls_converged=diagnostics["sls_converged"],
                          captured_admm=(captured_admm if sls_iteration is None
                                         else captured_admm[sls_iteration-1:sls_iteration]),
                          inputs={name: dict(shape=list(a.shape), dtype=str(a.dtype), weak_type=weak)
                                  for name, a, weak in zip(in_names, inputs, weak_types, strict=True)},
                          outputs={name: dict(shape=list(a.shape), dtype=str(a.dtype))
                                   for name, a in zip(out_names, expected, strict=True)})
            result = replay_component(baseline_component(kind, self.admm, self.sls), record,
                                      inputs, expected, self.args.component_repeats, self.jax, self.device)
            record.update(result)
            row["components"][kind] = record
            if self.args.save_component_fixtures and result["numerical_agreement"]:
                path = self.args.output_dir / "fixtures" / f"update-{step}" / kind
                save_fixture(path, record, inputs, expected)
            if kind in ADMM_COMPONENTS and not result["numerical_agreement"]:
                path = Path("unverified_diagnostic_fixtures") / f"update-{step}" / kind
                record["unverified_diagnostic_fixture"] = str(path)
                save_fixture(self.args.output_dir / path,
                             dict(record, fixture_status="unverified_replay_disagreement"),
                             inputs, expected)
        if any(not r["numerical_agreement"] for r in row["components"].values()):
            row["status"] = "replay_disagreed"
        else:
            row["status"] = "capture_incomplete" if missing else "complete"
        self.captures.clear()
