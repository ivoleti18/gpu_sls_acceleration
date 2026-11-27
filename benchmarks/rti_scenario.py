"""Reuse the example's exact model without its plotting/cache side effects."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any


MODEL_CONSTANTS = {"MASS", "GRAVITY", "JX", "JY", "JZ", "J", "J_INV"}
MODEL_FUNCTIONS = {
    "rotation_matrix", "euler_angle_rates_matrix",
    "rigid_body_3d_step", "dynamics", "cost", "build_piecewise_reference",
}


def load_example_model(checkout):
    """Compile unchanged AST nodes, retaining source filenames/line numbers.

    Importing the entire script would import plotting and set /tmp/jax_cache.
    Only physical constants and the named pure model definitions are loaded.
    No function body is rewritten, and main() is never executed.
    """
    import jax
    import jax.numpy as jnp
    source = Path(checkout) / "examples/quadrotor/quadrotor.py"
    tree = ast.parse(source.read_text(), filename=str(source))
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")],
                            level=0)]
    found = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in MODEL_CONSTANTS:
                nodes.append(node)
                found.add(target.id)
        elif isinstance(node, ast.FunctionDef) and node.name in MODEL_FUNCTIONS:
            nodes.append(node)
            found.add(node.name)
    if found != MODEL_CONSTANTS | MODEL_FUNCTIONS:
        raise RuntimeError(f"Example model interface changed: {found}")
    namespace = {"jax": jax, "jnp": jnp, "Any": Any}
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, str(source), "exec"), namespace)
    return SimpleNamespace(**{k: namespace[k] for k in found})


def build_scenario(checkout, horizon, sls_limit, admm_limit):
    import jax.numpy as jnp
    from gpu_sls.generic_mpc import GenericMPC, MPCConfig
    from gpu_sls.gpu_admm import ADMMConfig
    from gpu_sls.gpu_sls import SLSConfig
    from gpu_sls.gpu_sqp import SQPConfig
    from gpu_sls.utils.constraint_utils import (
        combine_constraints, make_constant_disturbance, make_control_box_constraints,
        make_state_box_constraints,
    )

    model = load_example_model(checkout)
    array = lambda values: jnp.asarray(values, dtype=jnp.float32)
    x0 = array([-.75, -.75, .25] + [0] * 9)
    goal = array([1, .8, .5] + [0] * 9)
    dt = .03
    # Keep the speed and duration of the upstream reference even for short horizons.
    reference = model.build_piecewise_reference(x0, goal, 110, dt)
    hover = model.MASS * model.GRAVITY
    u_ref = array([hover, 0, 0, 0])
    xmax = array([15, 15, 15, jnp.pi/2, jnp.pi/2, 10*jnp.pi, 5, 5, 5, 8, 8, 8])
    xmin = (-xmax).at[2].set(-1)
    umin, umax = array([0, -10, -10, -10]), array([2*hover, 10, 10, 10])
    constraints = combine_constraints(make_state_box_constraints(xmin, xmax),
                                      make_control_box_constraints(umin, umax))
    weights = array([25, 25, 25, 2, 2, .5, .5, .5, .5, .05, .05, .05] + [.01]*4)
    sls = SLSConfig(max_sls_iterations=sls_limit, sls_primal_tol=.01, rti=True,
                    max_initial_sqp_iterations=0, enable_fastsls=True, warm_start=True)
    sqp = SQPConfig(max_sqp_iterations=1, warm_start=True, line_search=False,
                    feas_tol=.01, step_tol=.0001)
    admm = ADMMConfig(eps_abs=.1, eps_rel=.01, rho_max=1e6, initial_rho=1.,
                      rho_update_frequency=25, max_iterations=admm_limit)
    controller = GenericMPC(
        sls, sqp, admm, MPCConfig(12, 4, horizon, weights, u_ref, dt),
        model.dynamics, constraints, array([[0, 0, .35]]), model.cost, 33,
        make_constant_disturbance(12, .03 * dt),
        X_in=jnp.tile(x0, (horizon+1, 1)), U_in=jnp.tile(u_ref, (horizon, 1)))
    return controller, model, x0, goal, reference


def reference_window(reference, goal, step, horizon):
    import jax.numpy as jnp
    indices = jnp.arange(horizon + 1) + step
    return jnp.where(indices[:, None] < len(reference),
                     reference[jnp.minimum(indices, len(reference)-1)], goal)
