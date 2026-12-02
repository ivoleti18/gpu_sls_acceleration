"""Compilation observations and synchronized timing of captured solver calls."""
from contextlib import contextmanager, redirect_stdout
import io
import json
import logging
import re
import time


SOLVE_INPUTS = ("reference", "parameter", "W", "x0", "X0", "U0", "V0", "w", "y",
                "rho", "obstacles", "h_ct_ws", "beta_ws", "mu_ws", "Phi_x_ws", "Phi_u_ws")
COMPILE_LINE = re.compile(r"Finished XLA compilation of (.+) in ([0-9.]+) sec")


def solve_signature(args):
    """Describe the dynamic argument signature for the fixed single-GPU benchmark."""
    return {
        name: dict(shape=list(value.shape), dtype=str(value.dtype),
                   weak_type=bool(value.weak_type), committed=bool(value.committed),
                   sharding=str(value.sharding), layout=str(value.format.layout))
        for name, value in zip(SOLVE_INPUTS, args, strict=True)
    }


@contextmanager
def observe_compiles(jax, controller):
    """Record JAX backend compile events in the core or wrapper of one run call."""
    events = []

    class Capture(logging.Handler):
        def emit(self, record):
            match = COMPILE_LINE.fullmatch(record.getMessage())
            if match:
                events.append(dict(
                    scope="solve" if controller.inside_solve else "wrapper",
                    function=match[1], backend_ms=float(match[2]) * 1000,
                ))

    # JAX 0.8.1 emits XLA compile completions here when log_compiles is enabled.
    logger = logging.getLogger("jax._src.dispatch")
    handler = Capture()
    logger.addHandler(handler)
    try:
        with jax.log_compiles(True):
            yield events
    finally:
        logger.removeHandler(handler)


def measure_core(solver, args, signature, executables, jax):
    """Prepare a compiled executable once per signature, then time its full result."""
    key = json.dumps(signature, sort_keys=True)
    jax.block_until_ready(args)
    jax.effects_barrier()
    compile_ms = None
    log = io.StringIO()
    with redirect_stdout(log):
        if key not in executables:
            start = time.perf_counter_ns()
            executable = solver.lower(*args).compile()
            # This measures the wall time to obtain an executable, with any
            # applicable in-process cache hits. Compilation never enters latency_ms.
            compile_ms = (time.perf_counter_ns() - start) / 1e6
            jax.block_until_ready(executable(*args))
            jax.effects_barrier()
            log.seek(0)
            log.truncate()
            executables[key] = executable

        start = time.perf_counter_ns()
        outputs = executables[key](*args)
        jax.block_until_ready(outputs)
        jax.effects_barrier()
        latency_ms = (time.perf_counter_ns() - start) / 1e6
    return outputs, latency_ms, compile_ms, log.getvalue()
