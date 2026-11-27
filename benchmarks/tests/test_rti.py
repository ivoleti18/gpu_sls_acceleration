import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rti_benchmark as bench
import source_isolation


class BenchmarkTests(unittest.TestCase):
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
