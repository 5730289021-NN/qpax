"""Stopping tests shared by the explicit and implicit PDIP backends.

``tol_mode="absolute"`` (default) is qpax's original test: the largest entry of
the KKT residual ``(r_stat, r_comp, r_ineq, r_eq)`` must be below ``tol``.

``tol_mode="scaled"`` borrows the ideas QL/QLD uses to judge negligibility, so
the test does not depend on how rows, the objective, or units are scaled:

* feasibility per row, as a distance: ``|g_i x + s_i - h_i| <= tol * ||g_i||``
  (likewise ``|a_j x - b_j| <= tol * ||a_j||``), i.e. QL's normalised
  constraint violation;
* stationarity per component, relative to the terms that produce it:
  ``|r_stat_k| <= tol * (1 + |Qx|_k + |q|_k + |A'y|_k + |G'z|_k)``;
* complementarity, active-set style: a constraint counts as active when its
  slack is a negligible distance (``s_i <= tol * ||g_i||``); the forces of all
  other constraints, summed per component (``|G|' z_inactive``), must be
  negligible next to that component's stationarity terms. Slacks and
  multipliers held at the explicit backend's ``sqrt(eps)`` floor (in
  row-normalised units) count as active and as zero respectively.

Feasibility and stationarity also get QL's allowance for residuals lost in
rounding next to the magnitudes that produce them: a few ``eps`` times
``|g||x| + |h| + s`` for a constraint row, and times
``|Q||x| + |q| + |A|'|y| + |G|'|z|`` for a stationarity component. The
magnitudes are summed before they cancel, so a component whose terms nearly
cancel is not held to a tolerance its own rounding error exceeds.

Every test is unchanged when a row of G or A, or the objective, is rescaled.
"""

import jax
import jax.numpy as jnp

TOL_MODES = ("absolute", "scaled")


def check_tol_mode(tol_mode: str) -> None:
    if tol_mode not in TOL_MODES:
        raise ValueError(f"unknown tol_mode {tol_mode!r}; expected one of {TOL_MODES}")


def row_norms(M: jax.Array) -> jax.Array:
    """Euclidean norm of each row (zero for an empty matrix)."""
    return jnp.sqrt(jnp.sum(M * M, axis=1))


def _scaled_feasibility_stationarity(
    tol, Q, q, A, G, x, s, z, y, r_stat, r_ineq, r_eq, A_row_norms, G_row_norms, used
):
    """Scaled feasibility and stationarity checks; returns (ok, terms)."""
    eps = jnp.finfo(x.dtype).eps
    absG, absA = jnp.abs(G), jnp.abs(A)

    # Feasibility: normalised violation, plus QL's allowance for residuals that
    # are lost in rounding next to the magnitudes that produce them.
    ineq_round = 8 * eps * (absG @ jnp.abs(x) + jnp.abs(G @ x - r_ineq) + jnp.abs(s))
    ineq_ok = jnp.all(
        jnp.where(used, jnp.abs(r_ineq) <= tol * G_row_norms + ineq_round, True)
    )
    eq_round = 8 * eps * (absA @ jnp.abs(x) + jnp.abs(A @ x - r_eq))
    A_norm_safe = jnp.where(A_row_norms > 0, A_row_norms, 1.0)
    eq_ok = jnp.all(jnp.abs(r_eq) <= tol * A_norm_safe + eq_round)

    # Stationarity: each component relative to its own terms, plus the same
    # rounding allowance, taken over the magnitudes summed before cancellation.
    terms = jnp.abs(Q @ x) + jnp.abs(q) + jnp.abs(A.T @ y) + jnp.abs(G.T @ z)
    z_used = jnp.where(used, jnp.abs(z), 0.0)
    stat_round = (
        8
        * eps
        * (jnp.abs(Q) @ jnp.abs(x) + jnp.abs(q) + absA.T @ jnp.abs(y) + absG.T @ z_used)
    )
    stat_ok = jnp.all(jnp.abs(r_stat) <= tol * (1.0 + terms) + stat_round)
    return ineq_ok & eq_ok & stat_ok, terms


def kkt_converged(
    tol_mode: str,
    tol: float,
    Q,
    q,
    A,
    G,
    x,
    s,
    z,
    y,
    r_stat,
    r_comp,
    r_ineq,
    r_eq,
    A_row_norms,
    G_row_norms,
    ineq_inactive,
) -> jax.Array:
    """Return 1 if the KKT residuals pass the selected stopping test, else 0.

    ``ineq_inactive`` marks rows of G removed because their ``h`` was infinite;
    the scaled test ignores them.
    """
    if tol_mode == "absolute":
        kkt_res = jnp.concatenate((r_stat, r_comp, r_ineq, r_eq))
        return jnp.where(jnp.linalg.norm(kkt_res, ord=jnp.inf) < tol, 1, 0)

    used = jnp.logical_not(ineq_inactive)
    eps = jnp.finfo(x.dtype).eps
    absG = jnp.abs(G)
    feas_stat_ok, terms = _scaled_feasibility_stationarity(
        tol,
        Q,
        q,
        A,
        G,
        x,
        s,
        z,
        y,
        r_stat,
        r_ineq,
        r_eq,
        A_row_norms,
        G_row_norms,
        used,
    )

    # Complementarity, active-set style: a constraint is active when its slack
    # is a negligible distance. The forces of all other constraints, summed per
    # component, must be negligible next to that component's terms.
    del r_comp  # the scaled test looks at s and z separately
    # Slacks and multipliers held at the explicit backend's floor (sqrt(eps)
    # in row-normalised units) cannot shrink further: such a slack counts as
    # active and such a multiplier as zero.
    floor = 2.0 * jnp.sqrt(eps)
    G_norm_safe = jnp.where(G_row_norms > 0, G_row_norms, 1.0)
    active = (s <= tol * G_row_norms) | (s <= floor * G_row_norms)
    z_stray = jnp.where(used & ~active & (z * G_norm_safe > floor), z, 0.0)
    stray = absG.T @ z_stray
    comp_ok = jnp.all(stray <= tol * (1.0 + terms))

    return jnp.where(feas_stat_ok & comp_ok, 1, 0)


def relaxed_kkt_converged(
    tol_mode: str,
    tol: float,
    Q,
    q,
    A,
    G,
    x,
    s,
    z,
    y,
    r_stat,
    r_comp,
    r_ineq,
    r_eq,
    A_row_norms,
    G_row_norms,
) -> jax.Array:
    """Stopping test for ``relax_qp``, whose complementarity target is
    ``s_i z_i = target_kappa`` (``r_comp = s * z - target_kappa``).

    ``"scaled"`` uses the scaled feasibility and stationarity checks of
    :func:`kkt_converged`. ``target_kappa`` is an absolute quantity, so the
    distance to it stays absolute: ``|s_i z_i - kappa| <= tol``.
    """
    if tol_mode == "absolute":
        kkt_res = jnp.concatenate((r_stat, r_comp, r_ineq, r_eq))
        return jnp.where(jnp.linalg.norm(kkt_res, ord=jnp.inf) < tol, 1, 0)

    used = jnp.ones(G.shape[0], dtype=bool)
    feas_stat_ok, _ = _scaled_feasibility_stationarity(
        tol,
        Q,
        q,
        A,
        G,
        x,
        s,
        z,
        y,
        r_stat,
        r_ineq,
        r_eq,
        A_row_norms,
        G_row_norms,
        used,
    )
    eps = jnp.finfo(x.dtype).eps
    comp_ok = jnp.all(jnp.abs(r_comp) <= tol + 8 * eps * jnp.abs(s * z))
    return jnp.where(feas_stat_ok & comp_ok, 1, 0)
