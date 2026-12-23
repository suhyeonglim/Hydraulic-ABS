"""Panel-based Legendre integration of predicted rates.

    * The signal on a local time window is represented as a
      piecewise-constant function with ``N_p`` equal-length panels.
      Network output  ``W``  of shape (B, n_heads, N_p) holds the panel
      values directly — i.e.  ``W[..., i]`` is the value on panel ``i``
      (time-ordered).

    * The panel representation is converted to a Legendre expansion
      (up to order ``max_order``) via a fixed, symbolically-computed
      matrix  ``coef_mat``.  The zeroth-order (DC) coefficient is the
      panel mean  ``a0 = mean(W)``; higher-order coefficients are
      ``A[n] = Σ_i coef_mat[n, i] · W[i]``,  ``n = 1..max_order``.

    * Analytic integration of the Legendre basis produces the smooth
      reconstruction of the signal and its integrals.  Hard initial
      conditions are enforced via the choice of integration constants
      ``I_k^{(n)}(-1) = 0``.

Two specialisations are exposed:

* ``BatchLPABasisMechanical``  — 2nd-order LPA.
  ``W`` represents **ẍ** on the window.  Reconstructs x, ẋ, ẍ with hard
  IC x(0)=x_0, ẋ(0)=v_0.  Used for the MC piston coordinate.

* ``BatchLPABasisPressure``    — 1st-order LPA.
  ``W`` represents **ṗ** on the window.  Reconstructs p, ṗ with hard
  IC p(0)=p_0.  Used for p_MC and each p_WC,i.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from config import NP_DTYPE, TF_DTYPE
from poly_utils import (
    build_legendre_symbolic_tables,
    pad_coeff_dict_to_common_width,
    differentiate_poly_matrix,
    get_legendre_panel_coefs_sympy_on_custom_panels,
)


# ================================================================= #
# Shared Legendre + panel tables
# ================================================================= #
def _eval_poly_matrix(poly_mat, x, dtype):
    """Horner evaluation of a matrix of polynomials (rows = basis idx)."""
    poly_mat = tf.convert_to_tensor(poly_mat, dtype=dtype)
    x = tf.convert_to_tensor(x, dtype=dtype)
    y = tf.zeros((tf.shape(poly_mat)[0], tf.shape(x)[0]), dtype=dtype)
    coeffs_rev = tf.reverse(poly_mat, axis=[1])
    for c in tf.unstack(coeffs_rev, axis=1):
        y = y * x[None, :] + c[:, None]
    return y


class _PanelLegendreGrid(tf.Module):
    """Precomputes everything needed to map panel values → reconstructed
    signal and its integrals on a local window.

    Parameters
    ----------
    T_seg       : float  — window length [s]
    Nt          : int    — collocation grid size
    gamma       : float  — time-to-xi stretch (xi = -1 + 2γ·t/T_seg)
    N_p         : int    — number of panels
    max_order   : int    — Legendre expansion order (uses orders 1..max_order
                           + the DC component).  Typically ``N_p - 1``.
    """
    def __init__(self, T_seg: float, Nt: int, gamma: float,
                 N_p: int, max_order: int, dtype):
        super().__init__()
        self.dtype = dtype
        self.T_seg = float(T_seg)
        self.Nt = int(Nt)
        self.gamma = float(gamma)
        self.N_p = int(N_p)
        self.max_order = int(max_order)
        if self.max_order < 1:
            raise ValueError("max_order must be >= 1")

        # time grid + xi mapping
        self.t_local_np = np.linspace(0.0, self.T_seg, self.Nt, dtype=NP_DTYPE)
        self.xi_np = (-1.0 + 2.0 * self.gamma
                       * (self.t_local_np / self.T_seg)).astype(NP_DTYPE)
        self.t_local = tf.constant(self.t_local_np, dtype=dtype)
        self.xi = tf.constant(self.xi_np, dtype=dtype)
        self.time_scale = tf.constant(2.0 * self.gamma / self.T_seg, dtype=dtype)

        # panel edges in xi ∈ [-1, +1], uniform partition
        panel_edges_np = np.linspace(-1.0, 1.0, self.N_p + 1,
                                      dtype=np.float64)
        self.panel_edges_np = panel_edges_np

        # Legendre polynomials P_n + integrals I1_n, I2_n (order 0..max_order)
        P_dict, I1_dict, I2_dict, _ = build_legendre_symbolic_tables(
            max_order=self.max_order, dtype=NP_DTYPE)
        common_width = self.max_order + 4
        P_poly_mat = pad_coeff_dict_to_common_width(
            P_dict, self.max_order, common_width, dtype=NP_DTYPE)
        I1_poly_mat = pad_coeff_dict_to_common_width(
            I1_dict, self.max_order, common_width, dtype=NP_DTYPE)
        I2_poly_mat = pad_coeff_dict_to_common_width(
            I2_dict, self.max_order, common_width, dtype=NP_DTYPE)
        Pd_poly_mat = differentiate_poly_matrix(P_poly_mat)

        self.P_poly_mat = tf.constant(P_poly_mat, dtype=dtype)
        self.I1_poly_mat = tf.constant(I1_poly_mat, dtype=dtype)
        self.I2_poly_mat = tf.constant(I2_poly_mat, dtype=dtype)
        self.Pd_poly_mat = tf.constant(Pd_poly_mat, dtype=dtype)

        # Caches — evaluate poly matrices on the collocation grid.
        # Separate the DC (order 0) row from orders 1..max_order so we can
        # multiply them with different coefficient sources (a0 vs A).
        self.P0_cache = _eval_poly_matrix(self.P_poly_mat[0:1], self.xi, dtype)[0]
        self.I1_0_cache = _eval_poly_matrix(self.I1_poly_mat[0:1], self.xi, dtype)[0]
        self.I2_0_cache = _eval_poly_matrix(self.I2_poly_mat[0:1], self.xi, dtype)[0]
        self.Pd0_cache = _eval_poly_matrix(self.Pd_poly_mat[0:1], self.xi, dtype)[0]

        self.P_cache = _eval_poly_matrix(self.P_poly_mat[1:], self.xi, dtype)     # (max_order, Nt)
        self.I1_cache = _eval_poly_matrix(self.I1_poly_mat[1:], self.xi, dtype)   # (max_order, Nt)
        self.I2_cache = _eval_poly_matrix(self.I2_poly_mat[1:], self.xi, dtype)   # (max_order, Nt)
        self.Pd_cache = _eval_poly_matrix(self.Pd_poly_mat[1:], self.xi, dtype)   # (max_order, Nt)

        # panel-to-Legendre matrix: coef_mat[n-1, i] = n-th Legendre coefficient
        # of the piecewise-constant signal with value 1 on panel i and 0 elsewhere
        # (for n = 1..max_order).  Shape: (max_order, N_p).
        coef_rows = [
            get_legendre_panel_coefs_sympy_on_custom_panels(
                order=n, panel_edges=panel_edges_np, dtype=NP_DTYPE)
            for n in range(1, self.max_order + 1)
        ]
        coef_mat_np = np.stack(coef_rows, axis=0).astype(NP_DTYPE)
        self.coef_mat = tf.constant(coef_mat_np, dtype=dtype)

        # DC weighting = 1/N_p so that a0 = mean(W)
        self.mean_vec = tf.constant(
            np.full((self.N_p,), 1.0 / float(self.N_p), dtype=NP_DTYPE),
            dtype=dtype)


# ================================================================= #
# 2nd-order LPA: x reconstruction from ẍ panel values
# ================================================================= #
class BatchLPABasisMechanical(tf.Module):
    """Panel-indexed 2nd-order LPA for a mechanical coordinate.

    Parameters
    ----------
    T_seg, Nt, gamma       : window geometry
    max_order              : number of Legendre orders kept (>= 1).
                             Input panel count ``N_p = max_order + 1``.

    Call
    ----
    amplitudes   : (B, n_heads, N_p)  — panel values of ẍ
    x0_batch     : (B, n_heads)       — x(0)
    xdot0_batch  : (B, n_heads)       — ẋ(0)

    Returns dict with x, xdot, xddot, xdddot on the local grid.
    Both hard ICs are enforced analytically.
    """

    def __init__(self, T_seg: float = 1.0, Nt: int = 257, gamma: float = 1.0,
                 max_order: int = 16, dtype=None, name=None):
        super().__init__(name=name)
        if dtype is None:
            dtype = getattr(tf, TF_DTYPE)
        self.dtype = dtype
        self.N_p = int(max_order) + 1
        self.max_order = int(max_order)
        self._grid = _PanelLegendreGrid(
            T_seg=T_seg, Nt=Nt, gamma=gamma,
            N_p=self.N_p, max_order=self.max_order, dtype=dtype)

        # expose frequently-used attrs
        self.T_seg = self._grid.T_seg
        self.Nt = self._grid.Nt
        self.gamma = self._grid.gamma
        self.time_scale = self._grid.time_scale
        self.t_local_np = self._grid.t_local_np
        self.t_local = self._grid.t_local
        self.coef_dim = self.N_p          # output dim of the network head

    def __call__(self, amplitudes, x0_batch, xdot0_batch):
        g = self._grid
        W = tf.convert_to_tensor(amplitudes, dtype=self.dtype)          # (B, j, N_p)
        x0 = tf.convert_to_tensor(x0_batch, dtype=self.dtype)
        v0 = tf.convert_to_tensor(xdot0_batch, dtype=self.dtype)

        # DC: a0 = mean(W)   (B, j)
        a0 = tf.reduce_sum(W * g.mean_vec[None, None, :], axis=-1)
        # Higher-order Legendre coefficients: A[.,.,n] = Σ_i coef_mat[n, i] · W[.,.,i]
        A = tf.einsum("on,bjn->bjo", g.coef_mat, W)                     # (B, j, max_order)

        # reconstructed signals on the local grid
        x_ddot_free = (a0[:, :, None] * g.P0_cache[None, None, :]
                       + tf.einsum("bjo,ot->bjt", A, g.P_cache))          # (B, j, Nt)
        # first integral of ẍ in ξ  →  ẋ(t) = v0 + (T/2γ)·[I1_0·a0 + I1_k·A]
        xdot_free = (a0[:, :, None] * g.I1_0_cache[None, None, :]
                     + tf.einsum("bjo,ot->bjt", A, g.I1_cache))
        xdot = v0[:, :, None] + xdot_free / g.time_scale
        # second integral  →  x(t) = x0 + v0·t + (T/2γ)²·[I2_0·a0 + I2_k·A]
        x_free = (a0[:, :, None] * g.I2_0_cache[None, None, :]
                  + tf.einsum("bjo,ot->bjt", A, g.I2_cache))
        x = (x0[:, :, None]
             + v0[:, :, None] * g.t_local[None, None, :]
             + x_free / (g.time_scale ** 2))
        # derivative of ẍ (jerk) — provided for optional diagnostics
        jerk_free = (a0[:, :, None] * g.Pd0_cache[None, None, :]
                     + tf.einsum("bjo,ot->bjt", A, g.Pd_cache))
        xdddot = g.time_scale * jerk_free

        # transpose to (B, Nt, j) to match old API
        x = tf.transpose(x, [0, 2, 1])
        xdot = tf.transpose(xdot, [0, 2, 1])
        xddot = tf.transpose(x_ddot_free, [0, 2, 1])
        xdddot = tf.transpose(xdddot, [0, 2, 1])
        return {
            "x": x, "xdot": xdot, "xddot": xddot, "xdddot": xdddot,
            "x_end": x[:, -1, :], "xdot_end": xdot[:, -1, :],
            "t_local": g.t_local,
        }


# ================================================================= #
# 1st-order LPA: p reconstruction from ṗ panel values
# ================================================================= #
class BatchLPABasisPressure(tf.Module):
    """Panel-indexed 1st-order LPA for a pressure channel.

    Call
    ----
    amplitudes : (B, n_heads, N_p)  — panel values of ṗ
    p0_batch   : (B, n_heads)       — p(0)

    Returns dict with p, pdot (each (B, Nt, n_heads)).
    Hard IC p(0)=p_0 enforced analytically.
    """
    def __init__(self, T_seg: float = 1.0, Nt: int = 257, gamma: float = 1.0,
                 max_order: int = 16, dtype=None, name=None):
        super().__init__(name=name)
        if dtype is None:
            dtype = getattr(tf, TF_DTYPE)
        self.dtype = dtype
        self.N_p = int(max_order) + 1
        self.max_order = int(max_order)
        self._grid = _PanelLegendreGrid(
            T_seg=T_seg, Nt=Nt, gamma=gamma,
            N_p=self.N_p, max_order=self.max_order, dtype=dtype)

        self.T_seg = self._grid.T_seg
        self.Nt = self._grid.Nt
        self.gamma = self._grid.gamma
        self.time_scale = self._grid.time_scale
        self.t_local_np = self._grid.t_local_np
        self.t_local = self._grid.t_local
        self.coef_dim = self.N_p

    def __call__(self, amplitudes, p0_batch):
        g = self._grid
        W = tf.convert_to_tensor(amplitudes, dtype=self.dtype)
        p0 = tf.convert_to_tensor(p0_batch, dtype=self.dtype)

        a0 = tf.reduce_sum(W * g.mean_vec[None, None, :], axis=-1)
        A = tf.einsum("on,bjn->bjo", g.coef_mat, W)

        pdot_free = (a0[:, :, None] * g.P0_cache[None, None, :]
                     + tf.einsum("bjo,ot->bjt", A, g.P_cache))
        p_free = (a0[:, :, None] * g.I1_0_cache[None, None, :]
                  + tf.einsum("bjo,ot->bjt", A, g.I1_cache))
        p = p0[:, :, None] + p_free / g.time_scale

        p = tf.transpose(p, [0, 2, 1])
        pdot = tf.transpose(pdot_free, [0, 2, 1])
        return {
            "p": p, "pdot": pdot,
            "p_end": p[:, -1, :], "t_local": g.t_local,
        }
