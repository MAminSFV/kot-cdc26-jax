"""JAX (Python) port of the CDC 2026 Koopman Operator Theory Tutorial Toolbox.

Importing ``kot_jax`` enables 64-bit floating-point precision in JAX so linear
algebra (pseudoinverse, ridge solves, eigendecomposition, and adaptive ODE
integration) matches MATLAB's IEEE 754 float64 behavior.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

__all__ = [
    "cartpole",
    "dictionaries",
    "edmd",
    "edmdc",
    "kmeans",
    "mpc",
    "multi_cartpole",
    "ode",
    "plotting",
]
