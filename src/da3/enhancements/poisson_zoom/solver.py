"""Screened Poisson solve on a pixel grid (docs/POISSON_ZOOM.md §3).

Unknowns: the pixels of a mask Omega. Every 4-neighbour edge (p, q) with at least one end in Omega carries a target
difference g_pq for x_q - x_p (the guidance field); an end outside Omega is fixed to the wide depth, which is the
discrete Dirichlet condition D = D_wide on the boundary of Omega. Energy

    E(x) = sum_edges (x_q - x_p - g_pq)^2 + lam * sum_{p in Omega} (x_p - wide_p)^2

whose normal equations (L + lam I) x = b are sparse, symmetric positive definite (every connected part of Omega
touches a fixed pixel, because the caller keeps Omega off the grid's outer ring). Pixels outside Omega are returned
unchanged (bit-identical), edges touching a non-finite fixed value are dropped.
"""

from __future__ import annotations

import numpy as np


def _edges(shape, omega, wide, gx, gy):
    """(p, q, g, p_in, q_in) of every usable edge, p / q flat indices, g = target x_q - x_p."""
    h, w = shape
    idx = np.arange(h * w).reshape(h, w)
    out = []
    for p, q, g in ((idx[:, :-1], idx[:, 1:], gx), (idx[:-1, :], idx[1:, :], gy)):
        p, q, g = p.ravel(), q.ravel(), np.asarray(g, np.float64).ravel()
        pi, qi = omega.ravel()[p], omega.ravel()[q]
        fin = np.isfinite(wide.ravel())
        keep = (pi | qi) & (pi | fin[p]) & (qi | fin[q]) & np.isfinite(g)
        out.append((p[keep], q[keep], g[keep], pi[keep], qi[keep]))
    return [np.concatenate(a) for a in zip(*out)]


def screened_poisson(wide, gx, gy, omega, lam: float = 0.0, direct_max: int = 300_000, rtol: float = 1e-10,
                     maxiter: int = 20_000):
    """wide (h, w): fixed values outside Omega and the screening target inside; gx (h, w-1) / gy (h-1, w): target
    x[:, 1:] - x[:, :-1] / x[1:, :] - x[:-1, :]; omega (h, w) bool. Returns (x (h, w) float64, info dict)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    wide = np.asarray(wide, np.float64)
    omega = np.asarray(omega, bool)
    h, w = wide.shape
    if omega[0].any() or omega[-1].any() or omega[:, 0].any() or omega[:, -1].any():
        raise ValueError("Omega must stay off the grid's outer ring (it needs a fixed boundary)")
    x = wide.copy()
    n = int(omega.sum())
    info = {"n": n, "method": "none", "iters": 0, "residual": 0.0}
    if n == 0:
        return x, info
    if not np.isfinite(wide[omega]).all() and lam > 0:
        raise ValueError("the screening target must be finite on Omega")
    unk = np.full(h * w, -1, np.int64)
    unk[np.flatnonzero(omega.ravel())] = np.arange(n)
    p, q, g, pin, qin = _edges((h, w), omega, wide, gx, gy)
    wf = wide.ravel()
    rows, cols, vals = [], [], []
    b = np.zeros(n)
    deg = np.zeros(n)
    # row p (p in Omega): (x_p - x_q) = -g ; row q (q in Omega): (x_q - x_p) = +g
    for a, c, s, a_in, c_in in ((p, q, -1.0, pin, qin), (q, p, 1.0, qin, pin)):
        ia = unk[a[a_in]]
        np.add.at(deg, ia, 1.0)
        np.add.at(b, ia, s * g[a_in])
        both = a_in & c_in
        rows.append(unk[a[both]])
        cols.append(unk[c[both]])
        vals.append(-np.ones(int(both.sum())))
        fixed = a_in & ~c_in
        np.add.at(b, unk[a[fixed]], wf[c[fixed]])
    if lam > 0:
        deg = deg + lam
        b = b + lam * wide.ravel()[omega.ravel()]
    if (deg <= 0).any():
        raise ValueError("an Omega pixel has no usable edge and lam = 0: the system is singular")
    A = sp.csr_matrix((np.concatenate(vals + [deg]), (np.concatenate(rows + [np.arange(n)]),
                                                     np.concatenate(cols + [np.arange(n)]))), shape=(n, n))
    if n <= direct_max:
        sol = spl.spsolve(A.tocsc(), b)
        info.update(method="direct")
    else:
        M = sp.diags(1.0 / A.diagonal())
        x0 = np.nan_to_num(wide.ravel()[omega.ravel()])
        it = [0]

        def cb(_):
            it[0] += 1

        try:
            sol, flag = spl.cg(A, b, x0=x0, rtol=rtol, maxiter=maxiter, M=M, callback=cb)
        except TypeError:                                   # scipy < 1.12 names it tol
            sol, flag = spl.cg(A, b, x0=x0, tol=rtol, maxiter=maxiter, M=M, callback=cb)
        info.update(method="cg", iters=it[0], converged=bool(flag == 0))
    info["residual"] = float(np.linalg.norm(A @ sol - b) / max(np.linalg.norm(b), 1e-300))
    x[omega] = sol                                          # row-major order = the unknowns' order
    return x, info


__all__ = ["screened_poisson"]
