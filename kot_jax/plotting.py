"""Shared plotting and table-formatting utilities using pure JAX arrays and Matplotlib."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import jax
import jax.numpy as jnp
import matplotlib

from kot_jax.mpc import MPCRunResult

jax.config.update("jax_enable_x64", True)

FORM_COLORS = (
    (0.00, 0.45, 0.74),  # Linear   — blue
    (0.00, 0.60, 0.20),  # Bilinear — green
    (0.85, 0.10, 0.10),  # GeKo     — red
    (0.75, 0.00, 0.75),  # KCF      — magenta
)
FORM_MARKERS = ("o", "s", "^", "d")


def configure_matplotlib(show: bool) -> None:
    """Switch to non-interactive ``Agg`` backend when ``show=False``."""
    if not show:
        matplotlib.use("Agg", force=True)


def marker_indices(npts: int, n_marks: int = 12) -> list[int]:
    """Evenly spaced marker indices including endpoints (matching MATLAB ``mk_idx``)."""
    if npts <= 1:
        return [0]
    raw = jnp.unique(
        jnp.concatenate(
            [
                jnp.array([0], dtype=jnp.int32),
                jnp.floor(jnp.linspace(0, npts - 1, n_marks) + 0.5).astype(jnp.int32),
                jnp.array([npts - 1], dtype=jnp.int32),
            ]
        )
    )
    return [int(v) for v in raw]


def finalize_figures(
    figs: Sequence[tuple[str, object]],
    *,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> None:
    """Save figures to ``save_dir`` (if provided) and optionally display them."""
    import matplotlib.pyplot as plt

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs:
            fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        for _, fig in figs:
            plt.close(fig)


def print_per_ic_mae_table(
    title: str,
    mae_matrix: jax.Array,
    model_names: Sequence[str],
    T_test: int,
) -> None:
    """Print per-IC aggregated MAE table with best-in-row highlighted."""
    print(f"\n   {title}")
    print(f"     mean_t ||x_hat - x*||,  averaged over T+1 = {T_test + 1} steps.")
    print("     (* marks lowest of the 4 forms for that IC)")
    header = "     " + f"{'IC':<3s}" + "".join(f"  {name:>13s}" for name in model_names)
    print(header)
    for i in range(mae_matrix.shape[0]):
        row = mae_matrix[i]
        best_val = float(jnp.min(row))
        tol = max(1e-12, 5e-5 * abs(best_val))
        cells = []
        for val_arr in row:
            val = float(val_arr)
            mark = "*" if abs(val - best_val) <= tol else " "
            cells.append(f"  {val:12.4e}{mark}")
        print(f"     {i + 1:<3d}" + "".join(cells))


def print_mpc_summary_table(
    subtitle: str,
    runs: Sequence[MPCRunResult],
    headers: Sequence[str],
    T_mpc: int,
) -> None:
    """Print MPC CPU & ISE summary table matching Part 2 scripts."""
    metric_names = ("mean CPU [s]", "median CPU", "worst CPU", "ISE_track")
    n_runs = len(runs)
    rows_data: list[list[float | None]] = [[None] * n_runs for _ in metric_names]
    for r, run in enumerate(runs):
        if run.cpu.size > 0:
            rows_data[0][r] = float(jnp.mean(run.cpu))
            rows_data[1][r] = float(jnp.median(run.cpu))
            rows_data[2][r] = float(jnp.max(run.cpu))
        rows_data[3][r] = float(run.ise)

    print("\n=========================================")
    print(f"   {subtitle}")
    print("=========================================")
    print(f"   {'Metric':<14s}" + "".join(f"  {h:>13s}" for h in headers))
    for k, mname in enumerate(metric_names):
        row = rows_data[k]
        valid = [v for v in row if v is not None]
        best_val = min(valid) if valid else None
        tol = max(1e-12, 5e-5 * abs(best_val)) if best_val is not None else 0.0
        cells = []
        for val in row:
            if val is None or best_val is None:
                cells.append(f"  {'n/a':>13s}")
            else:
                mark = "*" if abs(val - best_val) <= tol else " "
                cells.append(f"  {val:12.4e}{mark}")
        print(f"   {mname:<14s}" + "".join(cells))
    print(
        f"   {'steps':<14s}"
        + "".join(f"  {f'{run.t_done}/{T_mpc}':>13s}" for run in runs)
    )
    print("=========================================")


def plot_open_loop_comparison(
    *,
    t_ax: jax.Array,
    err_z_ms: list[jax.Array],
    err_z_1s: list[jax.Array],
    err_x_ms: list[jax.Array],
    err_x_1s: list[jax.Array],
    X_true_rep: jax.Array,
    X_hat_rep: list[jax.Array],
    model_names: Sequence[str],
    kernel_name_x: str,
    x1_label: str,
    x2_label: str,
    state_err_ylabel: str,
    phase_x1_label: str | None = None,
    phase_x2_label: str | None = None,
    extra_title: str = "",
    equilibria: tuple[list[float], list[float]] | None = None,
    equal_aspect: bool = False,
) -> list[tuple[str, object]]:
    """Create the 4 Part-1 open-loop evaluation figures directly from ``jax.Array``s."""
    import matplotlib.pyplot as plt

    figs: list[tuple[str, object]] = []
    suffix = f"  |  {extra_title}" if extra_title else ""
    mk_t = marker_indices(int(t_ax.size))

    # Figure 1: Feature-space rollout error (IC #1)
    # Omit exact zeros (e.g. t=0) with NaN to match MATLAB semilogy auto-scaling.
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for m, name in enumerate(model_names):
        ax1.semilogy(
            t_ax,
            jnp.where(err_z_ms[m][0] > 0.0, err_z_ms[m][0], jnp.nan),
            "-",
            color=FORM_COLORS[m],
            linewidth=2,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
        ax2.semilogy(
            t_ax,
            jnp.where(err_z_1s[m][0] > 0.0, err_z_1s[m][0], jnp.nan),
            "-",
            color=FORM_COLORS[m],
            linewidth=2,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
    ax1.set_ylabel(r"$\|\hat{z} - z^*\|$")
    ax1.set_title(f"Feature error (IC #1)  |  multi-step  |  {kernel_name_x}{suffix}")
    ax1.legend(loc="best")
    ax1.grid(True, which="both", alpha=0.4)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel(r"$\|\hat{z} - z^*\|$")
    ax2.set_title("Feature error (IC #1)  |  one-step")
    ax2.legend(loc="best")
    ax2.grid(True, which="both", alpha=0.4)
    fig1.tight_layout()
    figs.append(("fig1_feature_error", fig1))

    # Figure 2: State-space rollout error (IC #1)
    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for m, name in enumerate(model_names):
        ax1.semilogy(
            t_ax,
            jnp.where(err_x_ms[m][0] > 0.0, err_x_ms[m][0], jnp.nan),
            "-",
            color=FORM_COLORS[m],
            linewidth=2,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
        ax2.semilogy(
            t_ax,
            jnp.where(err_x_1s[m][0] > 0.0, err_x_1s[m][0], jnp.nan),
            "-",
            color=FORM_COLORS[m],
            linewidth=2,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
    ax1.set_ylabel(state_err_ylabel)
    ax1.set_title(f"State error (IC #1)  |  multi-step  |  {kernel_name_x}")
    ax1.legend(loc="best")
    ax1.grid(True, which="both", alpha=0.4)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel(state_err_ylabel)
    ax2.set_title("State error (IC #1)  |  one-step")
    ax2.legend(loc="best")
    ax2.grid(True, which="both", alpha=0.4)
    fig2.tight_layout()
    figs.append(("fig2_state_error", fig2))

    # Figure 3: State trajectories (IC #1)
    fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.plot(t_ax, X_true_rep[0], "k-", linewidth=2.5, label="True")
    ax2.plot(t_ax, X_true_rep[1], "k-", linewidth=2.5, label="True")
    for m, name in enumerate(model_names):
        ax1.plot(
            t_ax,
            X_hat_rep[m][0],
            "-",
            color=FORM_COLORS[m],
            linewidth=1.5,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
        ax2.plot(
            t_ax,
            X_hat_rep[m][1],
            "-",
            color=FORM_COLORS[m],
            linewidth=1.5,
            marker=FORM_MARKERS[m],
            markevery=mk_t,
            markersize=5,
            label=name,
        )
    ax1.set_ylabel(x1_label)
    ax1.set_title(f"Open-loop state prediction (IC #1)  |  {kernel_name_x}{suffix}")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.4)
    ax2.set_ylabel(x2_label)
    ax2.set_xlabel("Time [s]")
    ax2.legend(loc="best")
    ax2.grid(True, alpha=0.4)
    fig3.tight_layout()
    figs.append(("fig3_state_trajectories", fig3))

    # Figure 4: Phase portrait (IC #1)
    fig4, ax = plt.subplots(figsize=(7, 6))
    ax.plot(X_true_rep[0], X_true_rep[1], "k-", linewidth=2.5, label="True")
    for m, name in enumerate(model_names):
        mk_p = marker_indices(int(X_hat_rep[m].shape[1]))
        ax.plot(
            X_hat_rep[m][0],
            X_hat_rep[m][1],
            "-",
            color=FORM_COLORS[m],
            linewidth=1.5,
            marker=FORM_MARKERS[m],
            markevery=mk_p,
            markersize=5,
            label=name,
        )
    if equilibria is not None:
        ax.plot(equilibria[0], equilibria[1], "ko", markersize=8, label="Equilibria")
    ax.plot(
        float(X_true_rep[0, 0]),
        float(X_true_rep[1, 0]),
        "ks",
        markersize=10,
        markerfacecolor="y",
        label=r"$x_0$",
    )
    ax.set_xlabel(phase_x1_label if phase_x1_label is not None else x1_label)
    ax.set_ylabel(phase_x2_label if phase_x2_label is not None else x2_label)
    ax.set_title(f"Phase portrait (IC #1)  |  {kernel_name_x}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.4)
    if equal_aspect:
        ax.set_aspect("equal", adjustable="datalim")
    fig4.tight_layout()
    figs.append(("fig4_phase_portrait", fig4))

    return figs


def plot_mpc_closed_loop(
    *,
    runs: Sequence[MPCRunResult],
    headers: Sequence[str],
    mpc_mode: int,
    Ts: float,
    T_mpc: int,
    u_max_phys: float,
    x1_label: str,
    x2_label: str,
    u_label: str,
    form_name: str = "",
    ref_fun: Callable[[jax.Array], jax.Array] | None = None,
) -> list[tuple[str, object]]:
    """Create Part-2 closed-loop MPC figures directly from ``jax.Array``s."""
    import matplotlib.pyplot as plt

    figs: list[tuple[str, object]] = []
    if mpc_mode == 1:
        for run in runs:
            t_ax_r = jnp.arange(run.t_done + 1, dtype=jnp.float64) * Ts
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
            ax1.plot(t_ax_r, run.X[0], "b-", linewidth=2)
            if ref_fun is None:
                ax1.axhline(0.0, color="k", linestyle="--")
            ax1.set_ylabel(x1_label)
            ax1.set_title(
                f"{form_name} MPC, {run.label}  |  ISE={run.ise:.3e}  |  {run.t_done}/{T_mpc} steps"
            )
            ax1.grid(True, alpha=0.4)

            ax2.plot(t_ax_r, run.X[1], "b-", linewidth=2, label="x_2")
            if ref_fun is not None:
                ax2.plot(t_ax_r, ref_fun(t_ax_r), "k--", linewidth=1.5, label="reference")
                ax2.legend(loc="best")
            else:
                ax2.axhline(0.0, color="k", linestyle="--")
            ax2.set_ylabel(x2_label)
            ax2.grid(True, alpha=0.4)

            ax3.step(t_ax_r[:-1], run.U, where="post", color="b", linewidth=1.5)
            ax3.axhline(u_max_phys, color="r", linestyle="--")
            ax3.axhline(-u_max_phys, color="r", linestyle="--")
            ax3.set_ylabel(u_label)
            ax3.set_xlabel("Time [s]")
            ax3.grid(True, alpha=0.4)
            fig.tight_layout()
            figs.append((f"mpc_closed_loop_{run.label.replace('-', '_')}", fig))
    else:
        model_set_label = "multi-step" if mpc_mode == 2 else "one-step"
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for r, run in enumerate(runs):
            t_ax_r = jnp.arange(run.t_done + 1, dtype=jnp.float64) * Ts
            mk = marker_indices(int(t_ax_r.size))
            ax1.plot(
                t_ax_r,
                run.X[0],
                "-",
                color=FORM_COLORS[r],
                linewidth=1.8,
                marker=FORM_MARKERS[r],
                markevery=mk,
                markersize=5,
                label=headers[r],
            )
            ax2.plot(
                t_ax_r,
                run.X[1],
                "-",
                color=FORM_COLORS[r],
                linewidth=1.8,
                marker=FORM_MARKERS[r],
                markevery=mk,
                markersize=5,
                label=headers[r],
            )
            ax3.step(t_ax_r[:-1], run.U, where="post", color=FORM_COLORS[r], linewidth=1.5)
            idx_u = jnp.array(marker_indices(int(run.U.size)), dtype=jnp.int32)
            ax3.plot(
                t_ax_r[idx_u],
                run.U[idx_u],
                linestyle="none",
                marker=FORM_MARKERS[r],
                color=FORM_COLORS[r],
                markersize=5,
            )
            ax3.plot(
                [],
                [],
                "-",
                color=FORM_COLORS[r],
                marker=FORM_MARKERS[r],
                linewidth=1.5,
                markersize=5,
                label=headers[r],
            )

        if ref_fun is None:
            ax1.axhline(0.0, color="k", linestyle="--")
            ax2.axhline(0.0, color="k", linestyle="--")
        else:
            t_max_done = max(run.t_done for run in runs)
            t_ref_ax = jnp.arange(t_max_done + 1, dtype=jnp.float64) * Ts
            ax2.plot(t_ref_ax, ref_fun(t_ref_ax), "k--", linewidth=1.5, label="reference")

        ax1.set_ylabel(x1_label)
        ax1.set_title(f"MPC closed-loop  |  all 4 forms ({model_set_label})")
        ax1.legend(loc="best")
        ax1.grid(True, alpha=0.4)

        ax2.set_ylabel(x2_label)
        ax2.legend(loc="best")
        ax2.grid(True, alpha=0.4)

        ax3.axhline(u_max_phys, color="r", linestyle="--")
        ax3.axhline(-u_max_phys, color="r", linestyle="--")
        ax3.set_ylabel(u_label)
        ax3.set_xlabel("Time [s]")
        ax3.legend(loc="best")
        ax3.grid(True, alpha=0.4)

        fig.tight_layout()
        figs.append((f"mpc_closed_loop_all4_{model_set_label.replace('-', '_')}", fig))

    return figs
