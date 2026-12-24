"""
atoms.py — 单路径原子 φ(tau, nu, phi, theta) 及其对四个几何参数的导数

观测模型（MIMO-OTFS 单站 ISAC，发射端各天线发正交导频以便 AoD 可辨识）：
    mu[t, r, m, n] = g * a_t(theta)[t] * a_r(phi)[r]
                     * D_M(m - tau_tilde) * D_N(n - nu_tilde)
形状 (Nt, Nr, M, N)。展平时 flatten 顺序固定为 (t, r, m, n)。

所有导数均不含复增益 g —— 由 FIM 构造时再乘上。
"""

import numpy as np

from .geometry import (dirichlet, dirichlet_deriv, steering, steering_deriv,
                       steering_u, steering_u_deriv)


def path_atom(tau, nu, phi, theta, nr, nt, M, N):
    """返回 (Nt, Nr, M, N) 的单路径均值原子（不含 g）。"""
    a_t = steering_u(theta, nt)        # (nt,)，theta 为 u=sin(theta) 坐标
    a_r = steering_u(phi, nr)          # (nr,)
    m = np.arange(M)
    n = np.arange(N)
    dM = dirichlet(m - tau, M)         # (M,)
    dN = dirichlet(n - nu, N)          # (N,)
    core = dM[:, None] * dN[None, :]   # (M, N)
    return a_t[:, None, None, None] * a_r[None, :, None, None] * core[None, None]


def path_derivs(tau, nu, phi, theta, nr, nt, M, N):
    """返回 dict：{'tau','nu','phi','theta'} 各为 (Nt,Nr,M,N) 的导数（不含 g）。"""
    a_t = steering_u(theta, nt)
    a_r = steering_u(phi, nr)
    da_t = steering_u_deriv(theta, nt)
    da_r = steering_u_deriv(phi, nr)
    m = np.arange(M)
    n = np.arange(N)
    dM = dirichlet(m - tau, M)
    dN = dirichlet(n - nu, N)
    dD_M = dirichlet_deriv(m - tau, M)   # d/d(m-tau)
    dD_N = dirichlet_deriv(n - nu, N)

    core = dM[:, None] * dN[None, :]
    base = a_t[:, None, None, None] * a_r[None, :, None, None]

    d_tau = base * (-dD_M[:, None] * dN[None, :])[None, None]
    d_nu = base * (dM[:, None] * (-dD_N[None, :]))[None, None]
    d_phi = (a_t[:, None, None, None] * da_r[None, :, None, None]
             * core[None, None])
    d_theta = (da_t[:, None, None, None] * a_r[None, :, None, None]
               * core[None, None])
    return {"tau": d_tau, "nu": d_nu, "phi": d_phi, "theta": d_theta,
            "atom": base * core[None, None]}
