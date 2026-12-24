"""
fim.py — 联合 Fisher 信息矩阵、CRB、以及强弱路径耦合因子 kappa

核心量（方案 §一）：
    F = (2/sigma^2) * Re{ J^H J },  J 的列为 d mu / d theta_i
    CRB_joint        = inv(F)
    CRB_decoupled(2) = inv(F_22)     # 等价于"路径1参数已知"，即忽略
                                     # -F_12^T F_11^{-1} F_12 这一项
    kappa_i          = CRB_joint[i,i] / CRB_decoupled[i,i]

kappa 是确定量（与 SNR 无关，只依赖几何与功率比），不需要蒙特卡洛。
"""

import numpy as np

from .atoms import path_atom, path_derivs

PARAM_NAMES = ["tau", "nu", "phi", "theta", "Re(g)", "Im(g)"]


def build_jacobian(paths, nr, nt, M, N, numeric_dtau=False, h=1e-5):
    """构造 Jacobian J，形状 (D, 6*P)，D = nt*nr*M*N。

    paths: list of dict(tau=, nu=, phi=, theta=, g=)  —— g 是复标量
    """
    cols = []
    for p in paths:
        der = path_derivs(p["tau"], p["nu"], p["phi"], p["theta"],
                          nr, nt, M, N)
        g = complex(p["g"])
        for key in ("tau", "nu", "phi", "theta"):
            cols.append((g * der[key]).ravel())
        atom = der["atom"].ravel()
        cols.append(atom.copy())          # d/d Re(g)
        cols.append(1j * atom)            # d/d Im(g)
    return np.stack(cols, axis=1)


def real_jacobian(J):
    """实数化雅可比 JR = [Re J; Im J]（行堆叠）。

    因为 2 Re(J^H J) = JR^T JR，Fisher 信息矩阵就是 JR 的实 Gram 矩阵，
    而"强路径可解释的成分"也必须用**实数**正交投影来扣。用复数列空间投影
    会多扣 i*psi 这类模型切空间之外的方向（复增益对 (a, i a) 使单条路径的
    复秩比实数自由度少 1），把 kappa 系统性抬高 1.1--15 倍。
    """
    return np.vstack([J.real, J.imag])


def schur_real(JR1, JR2, sigma2=1.0):
    """实数正交投影的 Schur 补：S = (2/sigma2) JR2^T (I - P1) JR2。"""
    Q, _ = np.linalg.qr(JR1)
    R2 = JR2 - Q @ (Q.T @ JR2)
    S = (2.0 / sigma2) * (R2.T @ R2)
    return 0.5 * (S + S.T)


def fim_from_jacobian(J, sigma2=1.0):
    """F = (2/sigma2) Re(J^H J)，实对称。"""
    F = (2.0 / sigma2) * (J.conj().T @ J)
    return 0.5 * (F + F.conj().T).real


def fim_numeric(paths, nr, nt, M, N, sigma2=1.0, h=1e-5):
    """全数值 FIM：对 mu(theta) 逐参数中心差分。仅用于 A1 交叉验证。"""
    def mu_of(params):
        y = np.zeros((nt, nr, M, N), dtype=complex)
        for i, p in enumerate(paths):
            base = i * 6
            tau, nu, phi, theta = params[base:base + 4]
            g = params[base + 4] + 1j * params[base + 5]
            y += g * path_atom(tau, nu, phi, theta, nr, nt, M, N)
        return y

    flat = []
    for p in paths:
        flat += [p["tau"], p["nu"], p["phi"], p["theta"],
                 p["g"].real, p["g"].imag]
    flat = np.asarray(flat, dtype=float)
    J = np.zeros((nt * nr * M * N, flat.size), dtype=complex)
    for k in range(flat.size):
        dp = flat.copy(); dp[k] += h
        dm = flat.copy(); dm[k] -= h
        J[:, k] = ((mu_of(dp) - mu_of(dm)) / (2 * h)).ravel()
    return fim_from_jacobian(J, sigma2), J


def cramer_rao(F, jitter_rel=1e-12):
    """稳健求逆：加相对 jitter 并返回 cond 与 jitter 使用量。"""
    tr = np.trace(np.abs(F)) / F.shape[0]
    jit = jitter_rel * max(tr, 1e-30)
    Fi = np.linalg.inv(F + jit * np.eye(F.shape[0]))
    return Fi, np.linalg.cond(F)


def coupling_factor(paths, nr, nt, M, N, sigma2=1.0, weak_index=-1,
                    jitter_rel=1e-12):
    """返回 (kappa dict, 诊断 dict)。

    只对 weak_index 这条路径（默认最后一条）给出 tau/nu/phi/theta 四个
    参数的耦合恶化倍数。
    """
    P = len(paths)
    idx = weak_index % P
    base = idx * 6
    J = build_jacobian(paths, nr, nt, M, N)
    F = fim_from_jacobian(J, sigma2)

    # 联合 CRB 的弱路径块：用"列空间正交投影"实现 Schur 补
    #   S = J2^H (I - P1) J2,  P1 = 到 J1 列空间的正交投影
    # 直接用 F11^{-1} 会在 J1 病态时产生巨大数值误差（实测 S 出现 -1e5 级
    # 负特征值），因此改用 J1 的 SVD 截断构造投影矩阵，数学上等价、数值稳健。
    sub = slice(base, base + 6)
    F22 = F[sub, sub]
    JR = real_jacobian(J)
    JR1, JR2 = JR[:, :base], JR[:, base:base + 6]
    S = schur_real(JR1, JR2, sigma2)       # 实数正交投影（等价于 F 的 Schur 补）
    r_eff = int(np.linalg.matrix_rank(JR1))

    eigS = np.linalg.eigvalsh(S)
    ratio = float(eigS[0] / max(abs(eigS[-1]), 1e-30))
    # 判据：S 的最小特征值相对 F22 尺度 < 1e-9 -> 弱路径在该几何下与强路径
    # 不可分辨（CRB -> inf, kappa -> inf）
    scale = max(abs(np.linalg.eigvalsh(F22)[-1]), 1e-30)
    singular = bool(eigS[0] < 1e-9 * scale)

    if singular:
        CRB_joint_sub = None
        cond_S = float("inf")
    else:
        CRB_joint_sub, cond_S = cramer_rao(S, jitter_rel)
    CRB_dec, cond_dec = cramer_rao(F22, jitter_rel)

    kappa = {}
    for j, name in enumerate(PARAM_NAMES[:4]):
        kappa[name] = (float("inf") if singular
                       else float(CRB_joint_sub[j, j] / CRB_dec[j, j]))

    cond_F = float(np.linalg.cond(F))
    diag = {"cond_joint": cond_F, "cond_S": float(cond_S),
            "cond_decoupled": float(cond_dec), "F_size": F.shape[0],
            "rank_J1_eff": r_eff,
            "offblock_energy": float(np.linalg.norm(F[sub, :base])
                                     / max(np.linalg.norm(F), 1e-30)),
            "schur_min_over_F22_max": ratio,
            "singular": singular}
    return kappa, diag


def build_jacobian_keys(paths, nr, nt, M, N, keys):
    """按指定几何参数子集构造 Jacobian（每条路径 len(keys)+2 列）。"""
    cols = []
    for p in paths:
        d = path_derivs(p["tau"], p["nu"], p["phi"], p["theta"], nr, nt, M, N)
        g = complex(p["g"])
        for k in keys:
            cols.append((g * d[k]).ravel())
        a = d["atom"].ravel()
        cols.append(a.copy())
        cols.append(1j * a)
    return np.stack(cols, axis=1)


def coupling_factor_keys(paths, nr, nt, M, N, keys=("tau", "nu", "phi"),
                         sigma2=1.0, weak_index=-1):
    """把 kappa 定义在指定的估计参数集上（例如估计器真的估的 tau/nu/u_r）。

    kappa 不是纯几何量：分子（联合 CRB）与分母（解耦 CRB）都依赖参数集，
    因此报告 kappa 时必须说明"相对于哪一组待估参数"。
    """
    idx = weak_index % len(paths)
    m = len(keys) + 2
    base = idx * m
    J = build_jacobian_keys(paths, nr, nt, M, N, keys)
    F = fim_from_jacobian(J, sigma2)
    F22 = F[base:base + m, base:base + m]
    JR = real_jacobian(J)
    S = schur_real(JR[:, :base], JR[:, base:base + m], sigma2)
    eigS = np.linalg.eigvalsh(S)
    scale = max(abs(np.linalg.eigvalsh(F22)[-1]), 1e-30)
    singular = bool(eigS[0] < 1e-9 * scale)
    if singular:
        return {k: float("inf") for k in keys}, dict(singular=True)
    cj, _ = cramer_rao(S)
    cd, _ = cramer_rao(F22)
    return ({k: float(cj[j, j] / cd[j, j]) for j, k in enumerate(keys)},
            dict(singular=False,
                 schur_min_over_F22_max=float(eigS[0] / scale)))


def crb_abs(paths, nr, nt, M, N, sigma2=1.0, weak_index=-1,
            jitter_rel=1e-12):
    """返回弱路径 6 个参数的**绝对** CRB（A7 蒙特卡洛紧致性检验用）。

    Returns
    -------
    crb_joint : ndarray (6,)  联合 FIM 的 Schur 补给出的方差下界
    crb_dec   : ndarray (6,)  解耦（只用弱路径自身 FIM 22 块）的方差下界
    singular  : bool          弱路径与强路径在该几何下不可分辨（下界为 inf）
    """
    P = len(paths)
    idx = weak_index % P
    base = idx * 6
    J = build_jacobian(paths, nr, nt, M, N)
    F = fim_from_jacobian(J, sigma2)
    sub = slice(base, base + 6)
    F22 = F[sub, sub]
    JR = real_jacobian(J)
    S = schur_real(JR[:, :base], JR[:, base:base + 6], sigma2)

    eigS = np.linalg.eigvalsh(S)
    scale = max(abs(np.linalg.eigvalsh(F22)[-1]), 1e-30)
    singular = bool(eigS[0] < 1e-9 * scale)
    if singular:
        return np.full(6, np.inf), np.diag(cramer_rao(F22, jitter_rel)[0]), True
    cj, _ = cramer_rao(S, jitter_rel)
    cd, _ = cramer_rao(F22, jitter_rel)
    return np.diag(cj).real.copy(), np.diag(cd).real.copy(), False


def two_path_config(dphi, dtau=0.0, dnu=0.0, dtheta=None, dG_dB=20.0,
                    g_weak=1.0):
    """构造两路径配置：强通信散射体 + 弱雷达目标。

    dphi/dtheta 单位为 rad；dtau/dnu 单位为 DD 网格（无量纲）。
    dG_dB = 20*log10(|g_strong|/|g_weak|)。
    """
    if dtheta is None:
        dtheta = dphi
    g_strong = g_weak * 10 ** (dG_dB / 20.0)
    return [
        dict(tau=0.0, nu=0.0, phi=0.0, theta=0.0, g=g_strong),
        dict(tau=0.0 + dtau, nu=0.0 + dnu, phi=float(dphi),
             theta=float(dtheta), g=g_weak),
    ]

def crb_abs_keys(paths, nr, nt, M, N, keys=("tau", "nu", "phi"),
                 sigma2=1.0, weak_index=-1, jitter_rel=1e-12):
    """同 crb_abs，但参数集可指定（Nt=1 时 theta 不可辨识，必须用 3 几何 + 2 增益）。"""
    idx = weak_index % len(paths)
    m = len(keys) + 2
    base = idx * m
    J = build_jacobian_keys(paths, nr, nt, M, N, keys)
    F = fim_from_jacobian(J, sigma2)
    F22 = F[base:base + m, base:base + m]
    JR = real_jacobian(J)
    S = schur_real(JR[:, :base], JR[:, base:base + m], sigma2)
    eigS = np.linalg.eigvalsh(S)
    scale = max(abs(np.linalg.eigvalsh(F22)[-1]), 1e-30)
    singular = bool(eigS[0] < 1e-9 * scale)
    cd = np.diag(cramer_rao(F22, jitter_rel)[0]).real.copy()
    if singular:
        return np.full(m, np.inf), cd, True
    cj = np.diag(cramer_rao(S, jitter_rel)[0]).real.copy()
    return cj, cd, False
