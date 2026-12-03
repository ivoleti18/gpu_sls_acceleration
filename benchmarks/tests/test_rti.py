import importlib
from contextlib import nullcontext
import logging
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rti_benchmark as bench
from rti_components import (compare_outputs, convergence_label, load_fixture, same_diagnostics,
                            save_fixture, SCHEMAS)
import source_isolation
from rti_timing import measure_core, observe_compiles, solve_signature


class BenchmarkTests(unittest.TestCase):
    def test_failed_outputs_report_errors_using_existing_tolerance(self):
        import numpy as np

        expected = np.array([1., 2., 3., np.nan], dtype=np.float32)
        actual = np.array([1.000001, 4., 3., 0.], dtype=np.float32)
        result = compare_outputs(["gain"], [expected], [actual])
        error = result["output_errors"]["gain"]
        self.assertEqual(error["max_abs_index"], [1])
        self.assertEqual((error["expected_at_max"], error["actual_at_max"]), (2., 4.))
        self.assertAlmostEqual(error["relative_l2_error"], 2 / np.sqrt(14))
        self.assertEqual(error["max_abs_error"], 2.)
        self.assertEqual((error["expected_nonfinite"], error["actual_nonfinite"]), (1, 0))
        self.assertEqual(error["outside_tolerance_count"], 2)
        self.assertEqual(error["outside_tolerance_fraction"], .5)
        self.assertEqual(error["actual_shape"], [4])
        self.assertEqual(error["expected_dtype"], "float32")

    def test_shape_mismatch_diagnostics_do_not_broadcast(self):
        import numpy as np

        result = compare_outputs(["gain"], [np.ones((1, 2))], [np.ones(2, dtype=np.float32)])
        error = result["output_errors"]["gain"]
        self.assertEqual(error["expected_shape"], [1, 2])
        self.assertEqual(error["actual_dtype"], "float32")
        self.assertIsNone(error["max_abs_error"])
        self.assertIsNone(error["outside_tolerance_count"])

    def test_fixtures_keep_argument_order_shape_and_dtype(self):
        import numpy as np

        record = {"component": "admm_setup", "mpc_update": 5}
        in_names, out_names = SCHEMAS[record["component"]]
        inputs = tuple(np.array(i, dtype=np.float32) for i in range(len(in_names)))
        expected = tuple(np.array([i], dtype=np.float32) for i in range(len(out_names)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture"
            save_fixture(path, record, inputs, expected)
            metadata, actual_inputs, actual_outputs = load_fixture(path)
        self.assertEqual(metadata, record)
        for wanted, actual in zip(inputs + expected, actual_inputs + actual_outputs, strict=True):
            np.testing.assert_array_equal(wanted, actual, strict=True)

    def test_capture_requires_same_work_and_labels_capped_updates(self):
        baseline = [("sqp", (0, False)), ("admm", (12, .01, .02, .1, .1, True)),
                    ("sls", (1, .02, False))]
        close = [baseline[0], ("admm", (12, .01000001, .02, .1, .1, True)), baseline[2]]
        self.assertTrue(same_diagnostics(baseline, close))
        close[1] = ("admm", (13, .01, .02, .1, .1, True))
        self.assertFalse(same_diagnostics(baseline, close))
        log = "ADMM done: Total Iterations=12 converged=True"
        summary = bench.diagnostic_record(baseline, log, True)
        self.assertEqual(convergence_label(summary, 1), "capped_nonconverged")
        self.assertEqual(convergence_label(summary, 2), "unverified")

    def test_inner_failure_and_replay_disagreement(self):
        events = [("sqp", (0, False)), ("admm", (399, 1., .1, .1, .1, False)),
                  ("sls", (1, .2, False)), ("admm", (2, .01, .01, .1, .1, True)),
                  ("sls", (2, .001, True))]
        log = ("ADMM done: Total Iterations=399 converged=False\n"
               "ADMM done: Total Iterations=2 converged=True\n")
        result = bench.diagnostic_record(events, log, True)
        self.assertTrue(result["sls_converged"])
        self.assertFalse(result["inner_convergence_verified"])
        events = events[:1] + events[-2:]
        log = log.splitlines()[1]
        self.assertTrue(bench.diagnostic_record(events, log, True)["inner_convergence_verified"])
        self.assertFalse(bench.diagnostic_record(events, log, False)["inner_convergence_verified"])
        self.assertFalse(bench.diagnostic_record(events, "", True)["inner_convergence_verified"])

    def test_timer_waits_for_warm_state_and_effects(self):
        order = []
        c = SimpleNamespace(**{k: 0 for k in bench.WARM},
                            config=SimpleNamespace(W=0, u_ref=0), obstacles=0)
        def run(*args):
            order.append("run")
            c.beta_ws = 17
            return "output"
        c.run = run
        jax = SimpleNamespace(block_until_ready=lambda tree: order.append(tree),
                              effects_barrier=lambda: order.append("barrier"))
        def clock():
            order.append("clock")
            return len(order) * 1_000_000
        with patch.object(bench.time, "perf_counter_ns", clock):
            bench.measured_update(c, (1, 2, 3), jax)
        self.assertEqual(order[1:4], ["barrier", "clock", "run"])
        self.assertEqual(order[4][1]["beta_ws"], 17)
        self.assertEqual(order[-2:], ["barrier", "clock"])

    def test_core_only_times_warmed_executable_and_tracks_signature_changes(self):
        calls = []
        arg = SimpleNamespace(shape=(), dtype="float32", weak_type=True, committed=True,
                              sharding="GPU", format=SimpleNamespace(layout="scalar"))
        args = (arg,) * 16
        first = solve_signature(args)
        arg.weak_type = False
        second = solve_signature(args)
        self.assertNotEqual(first, second)

        def executable(*received):
            self.assertEqual(received, args)
            calls.append("execute")
            return ("all", "outputs")

        def lower(*received):
            self.assertEqual(received, args)
            calls.append("lower")
            return SimpleNamespace(compile=lambda: calls.append("compile") or executable)

        def clock():
            calls.append("clock")
            return len(calls) * 1_000_000

        jax = SimpleNamespace(block_until_ready=lambda tree: calls.append(tree),
                              effects_barrier=lambda: calls.append("barrier"))
        solver = SimpleNamespace(lower=lower)
        cache = {}
        with patch("rti_timing.time.perf_counter_ns", clock):
            result = measure_core(solver, args, second, cache, jax)
            self.assertEqual(result[2], 3)
            self.assertEqual(calls, [args, "barrier", "clock", "lower", "compile", "clock",
                                     "execute", result[0], "barrier", "clock",
                                     "execute", result[0], "barrier", "clock"])
            calls.clear()
            self.assertIsNone(measure_core(solver, args, second, cache, jax)[2])
            self.assertNotIn("compile", calls)

    def test_compile_events_distinguish_solver_and_wrapper(self):
        jax = SimpleNamespace(log_compiles=lambda _: nullcontext())
        controller = SimpleNamespace(inside_solve=True)
        logger = logging.getLogger("jax._src.dispatch")
        with observe_compiles(jax, controller) as events:
            logger.warning("Finished XLA compilation of jit(sqp) in 1.2 sec")
            controller.inside_solve = False
            logger.warning("Finished XLA compilation of jit(cond) in 0.02 sec")
        self.assertEqual(events, [
            dict(scope="solve", function="jit(sqp)", backend_ms=1200),
            dict(scope="wrapper", function="jit(cond)", backend_ms=20),
        ])

    def test_print_free_agreement_does_not_verify_counts_directly(self):
        events = [("sqp", (0, False)), ("admm", (2, .01, .01, .1, .1, True)),
                  ("sls", (1, .001, True))]
        log = "ADMM done: Total Iterations=2 converged=True"
        diagnostics = bench.diagnostic_record(events, log, True)
        outputs = (1.,) * len(bench.RAW)
        silent = bench.core_record(outputs, 1., None, "", outputs, diagnostics, print_enabled=False)
        self.assertIsNone(silent["admm_counts_match"])
        self.assertEqual(silent["iteration_evidence"], "inferred_from_ordinary_agreement")
        self.assertTrue(silent["inner_convergence_attributed"])
        printed = bench.core_record(outputs, 1., None, "", outputs, diagnostics, print_enabled=True)
        self.assertFalse(printed["inner_convergence_attributed"])
        mismatch = bench.core_record(outputs, 1., None, "", (0.,) * len(outputs),
                                     diagnostics, print_enabled=False)
        self.assertFalse(mismatch["inner_convergence_attributed"])

    def test_pinned_namespace_wins_over_foreign_regular_package(self):
        # Load just the namespace and dependency-free source files on this laptop.
        load = importlib.import_module
        names = ["gpu_sls", "gpu_sls.external.primal_dual_ilqr.primal_dual_ilqr"]
        with tempfile.TemporaryDirectory() as tmp:
            foreign = Path(tmp) / "gpu_sls"
            foreign.mkdir()
            (foreign / "__init__.py").write_text("raise RuntimeError('foreign import')")
            (foreign / "foreign_only.py").touch()
            with patch.object(sys, "path", [tmp, *sys.path]), patch.object(sys, "meta_path", sys.meta_path[:]), patch.dict(sys.modules):
                with patch.object(importlib, "import_module", side_effect=lambda n: load(
                        names[int("external" in n)])):
                    info = source_isolation.select_source(bench.ROOT)
                self.assertIn(str(bench.ROOT / "src/gpu_sls"), info["module_origins"]["gpu_sls"]["search_paths"])
                with self.assertRaises(ModuleNotFoundError):
                    load("gpu_sls.foreign_only")
                with self.assertRaisesRegex(RuntimeError, "before solver imports"):
                    source_isolation.select_source(bench.ROOT)
