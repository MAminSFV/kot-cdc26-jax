"""Auxiliary function to generate an N-dimensional Cartesian grid (JAX port of generate_n_d_grid.m)."""

from __future__ import annotations

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import generate_n_d_grid

__all__ = ["generate_n_d_grid"]
