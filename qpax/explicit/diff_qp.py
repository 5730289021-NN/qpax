import functools

import jax
import jax.numpy as jnp

from qpax._convergence import check_tol_mode
from qpax.explicit.pdip import factorize_kkt, solve_kkt_rhs, solve_qp
from qpax.explicit.pdip_relaxed import relax_qp


def optnet_derivatives(dz, dlam, dnu, z, lam, nu):
    dl_dQ = 0.5 * (jnp.outer(dz, z) + jnp.outer(z, dz))
    dl_dA = jnp.outer(dnu, z) + jnp.outer(nu, dz)
    dl_dG = jnp.diag(lam) @ (jnp.outer(dlam, z) + jnp.outer(lam, dz))

    dl_dq = dz
    dl_db = -dnu
    dl_dh = -lam * dlam

    return dl_dQ, dl_dq, dl_dA, dl_db, dl_dG, dl_dh


def diff_qp(Q, q, A, b, G, h, z, s, lam, nu, dl_dz):
    ns = len(h)
    nnu = len(b)
    cotangent_dtype = dl_dz.dtype

    P_inv_vec, L_H, L_F = factorize_kkt(Q, G, A, s, lam)

    dz, ds, dlam_tilde, dnu = solve_kkt_rhs(
        G,
        A,
        s,
        lam,
        P_inv_vec,
        L_H,
        L_F,
        -dl_dz,
        jnp.zeros(ns, dtype=cotangent_dtype),
        jnp.zeros(ns, dtype=cotangent_dtype),
        jnp.zeros(nnu, dtype=cotangent_dtype),
    )

    # recover real dlam from our modified (symmetrized) KKT system
    dlam = dlam_tilde / lam

    return optnet_derivatives(dz, dlam, dnu, z, lam, nu)


@functools.cache
def _make_primal(tol_mode: str):
    """One differentiable solve per stopping test (custom_vjp functions cannot
    take a string argument, so ``tol_mode`` is fixed per function)."""

    @jax.custom_vjp
    def primal(Q, q, A, b, G, h, solver_tol=1e-5, target_kappa=1e-3, max_iter=30):

        x, s, z, y, _, _ = solve_qp(
            Q,
            q,
            A,
            b,
            G,
            h,
            solver_tol=solver_tol,
            max_iter=max_iter,
            tol_mode=tol_mode,
        )
        return x

    # these two functions are only called when we diff solve_qp_x

    def primal_forward(
        Q, q, A, b, G, h, solver_tol=1e-5, target_kappa=1e-3, max_iter=30
    ):

        x, s, z, y, _, _ = solve_qp(
            Q,
            q,
            A,
            b,
            G,
            h,
            solver_tol=solver_tol,
            max_iter=max_iter,
            tol_mode=tol_mode,
        )
        xr, sr, zr, yr, _, _ = relax_qp(
            Q,
            q,
            A,
            b,
            G,
            h,
            x,
            s,
            z,
            y,
            solver_tol=solver_tol,
            target_kappa=target_kappa,
            max_iter=max_iter,
            tol_mode=tol_mode,
        )
        res = (Q, q, A, b, G, h, xr, sr, zr, yr)
        return x, res

    def primal_backward(res, input_grad):

        Q, q, A, b, G, h, xr, sr, zr, yr = res

        return (
            *diff_qp(Q, q, A, b, G, h, xr, sr, zr, yr, input_grad),
            None,
            None,
            None,
        )

    primal.defvjp(primal_forward, primal_backward)
    return primal


def solve_qp_primal(
    Q,
    q,
    A,
    b,
    G,
    h,
    solver_tol=1e-5,
    target_kappa=1e-3,
    max_iter=30,
    tol_mode="absolute",
):
    """Solve a QP and return x, differentiable via the relaxed KKT system.

    ``tol_mode`` selects the stopping test of both the forward ``solve_qp``
    and ``relax_qp``, which produces the point the gradients are taken at
    (``"absolute"`` default, or ``"scaled"``; see ``qpax._convergence``).
    """
    check_tol_mode(tol_mode)
    return _make_primal(tol_mode)(Q, q, A, b, G, h, solver_tol, target_kappa, max_iter)
