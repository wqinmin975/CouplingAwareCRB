"""
geometry.py — 物理量 <-> 离散网格映射，导向矢量，Dirichlet 泄漏核及其导数

约定（全文统一，务必不要改）：
  1) 时延用"网格单位" tau_tilde = tau * M * df  （无量纲），无窗 OTFS 时延
     方向响应为 D_M(m - tau_tilde)，D_M 见 dirichlet()。
  2) 多普勒同理 nu_tilde = nu * N * T。
  3) 角度用弧度，ULA 半波长间距，导向矢量 a(theta)[n] = exp(j*pi*n*sin(theta))。
  4) 所有 DLL 的归一化：|a|=sqrt(N)，即 a 未做 1/sqrt(N) 归一；D_M 的
     sum 归一为 1。这一约定会在 FIM 里产生一个 N_ant 的常数因子，若与原文
     的 74x 不符，第一嫌疑就是这里（见方案 §六 风险 1）。
"""

import numpy as np

EPS = 1e-12


def steering(theta, n_ant):
    """ULA 导向矢量（半波长间距，不做 1/sqrt(N) 归一）。

    theta 可为标量，返回 (n_ant,)；也可为 (G,) 数组，返回 (G, n_ant)。
    """
    scalar = np.ndim(theta) == 0
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    n = np.arange(n_ant)[None, :]
    a = np.exp(1j * np.pi * n * np.sin(theta)[:, None])
    return a[0] if scalar else a


def steering_u(u, n_ant):
    """u 空间（u = sin(theta)）导向矢量：a(u)[n] = exp(j*pi*n*u)。

    角度网格 u_g = -1 + 2g/G 时，G 个导向矢量构成正交 DFT 矩阵（当 G<=N_ant
    且取 G 点等间隔时），这是 A^HA 逐频点块对角的充要条件之一。
    """
    scalar = np.ndim(u) == 0
    u = np.atleast_1d(np.asarray(u, dtype=float))
    n = np.arange(n_ant)[None, :]
    a = np.exp(1j * np.pi * n * u[:, None])
    return a[0] if scalar else a


def steering_u_deriv(u, n_ant):
    """d a / d u = j*pi*n*a（解析）。"""
    scalar = np.ndim(u) == 0
    u = np.atleast_1d(np.asarray(u, dtype=float))
    n = np.arange(n_ant)[None, :]
    a = np.exp(1j * np.pi * n * u[:, None])
    d = 1j * np.pi * n * a
    return d[0] if scalar else d


def steering_deriv(theta, n_ant):
    """da/dtheta 的解析式：j*pi*n*cos(theta)*a(theta)。"""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    n = np.arange(n_ant)[None, :]
    a = np.exp(1j * np.pi * n * np.sin(theta)[:, None])
    d = 1j * np.pi * n * np.cos(theta)[:, None] * a
    return d


def dirichlet(x, M):
    """无窗（矩形窗）M 点 DFT 的 Dirichlet 核，单位网格输入。

        D_M(x) = (1/M) * sum_{k=0}^{M-1} exp(j*2*pi*k*x/M)
               = exp(j*pi*x*(M-1)/M) * sinc(x)/sinc(x/M)

    性质：x 取整数且 M 整除 x 时 D=delta（正交），离开网格点即泄漏。
    该闭式用 sinc 比写 sin/sin 更稳（sinc(x/M) 只在 x=0 mod M 处为 0，
    而我们只在 |x|<M/2 内使用，永不触发）。
    """
    x = np.asarray(x, dtype=float)
    phase = np.exp(1j * np.pi * x * (M - 1) / M)
    s1 = np.sinc(x)          # sin(pi x)/(pi x)
    s2 = np.sinc(x / M)
    # |x| < M/2 内：s2 仅在 x=0 处为 0，此时 s1 亦为 0 -> 取极限 1；
    # x 为整数 k != 0 时 s1=0 -> 取 0（正交）。
    safe = np.abs(s2) > EPS
    ratio = np.where(safe, s1 / np.where(safe, s2, 1.0),
                     np.where(np.abs(s1) > EPS, 0.0, 1.0))
    return phase * ratio


def _sinc_deriv(t):
    """np.sinc 的解析导数：sinc'(t) = (pi*t*cos(pi*t) - sin(pi*t)) / (pi*t^2)。

    t=0 处极限为 0（用 where 处理）。
    """
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    nz = np.abs(t) > 1e-8
    tt = t[nz]
    out[nz] = (np.pi * tt * np.cos(np.pi * tt) - np.sin(np.pi * tt)) / (
        np.pi * tt ** 2
    )
    return out


def dirichlet_deriv(x, M):
    """d D_M(x) / d x 的解析式（对 x 求导，非对参数求导）。

    D(x) = exp(j*phi(x)) * r(x),  phi = pi*x*(M-1)/M, r = sinc(x)/sinc(x/M)
    D'(x) = exp(j*phi) * [ j*pi*(M-1)/M * r + r'(x) ]
    r'(x) = [ sinc'(x)*sinc(x/M) - sinc(x)*sinc'(x/M)/M ] / sinc(x/M)^2
    """
    x = np.asarray(x, dtype=float)
    s1 = np.sinc(x)
    s2 = np.sinc(x / M)
    s2 = np.where(np.abs(s2) < EPS, EPS, s2)  # 保护
    ds1 = _sinc_deriv(x)
    ds2 = _sinc_deriv(x / M) / M
    phase = np.exp(1j * np.pi * x * (M - 1) / M)
    r = s1 / s2
    dr = (ds1 * s2 - s1 * ds2) / (s2 ** 2)
    return phase * (1j * np.pi * (M - 1) / M * r + dr)


def grid_axes(M, N):
    """返回 DD 域网格索引轴（m:0..M-1, n:0..N-1）。"""
    return np.arange(M), np.arange(N)


def tau_nu_to_physical(tau_tilde, nu_tilde, M, N, df, T):
    """网格单位 -> 物理单位，便于出图/报告。"""
    return tau_tilde / (M * df), nu_tilde / (N * T)
