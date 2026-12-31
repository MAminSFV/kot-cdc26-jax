"""Auxiliary function to generate a polynomial dictionary (JAX port of poly_dict.m)."""

from __future__ import annotations

import kot_jax  # noqa: F401 - enables jax_enable_x64
from kot_jax.dictionaries import poly_dict, poly_exponents_edmd

__all__ = ["poly_dict", "poly_exponents_edmd"]
